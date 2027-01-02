# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULE OF integrate.invariant_drift (sensitivity/rules_sensitivity.mojo `SensitivityRules` is its one door), in y, args and weights, of
every answer that is a number: one call of integrate.invariant_drift_vjp with the node's own arguments, the gradient of the answer and the answer's name.
What each answer hands the values is that function's (sensitivity/drift_cells.mojo THE TRANSPOSE OF THE OTHER ANSWERS).

max_drift and scale are the number of one time, the first at which it is the largest: where another time overtakes it their derivative jumps, as that of any
maximum does. A relative drift over a size of 0 has none, and is refused. The times have none: a quantity's own derivative in t is not followed.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RuleBuild, RuleCall, rule_mark
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened

#: the rule's number, in the sensitivity family's second block (23340 .. 23359)
comptime DRIFT_RULE = 23350
comptime _RELATIVE = 2
comptime _SCALE = 4


def drift_rule_find(name: String) -> Int:
    return DRIFT_RULE if name == "integrate.invariant_drift" else -1


def drift_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "integrate.invariant_drift":
        return String(". Its rule serves values, drift, relative, max_drift and scale in y, args and weights. The times have none")
    if name == "integrate.invariant_drift_vjp":
        return String(". It is itself the gradient of integrate.invariant_drift; a second derivative of the program is differentiate.hessian's")
    return String("")


def rule_drift(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of values, drift, relative, max_drift or scale: outputs 0 .. 4."""
    var y = call.array("y")
    var other = call.array("args")
    var place = 1  # (the vjp's outputs: grad_y, grad_args, grad_weights, each at its own number whether the others are there or not)
    if other < 0:
        other = call.array("weights")
        place = 2
    if call.output > _SCALE or y < 0 or not rule_named_only(call, [String("y"), String("t"), String("args"), String("weights")]):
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
    var answers: List[String] = ["values", "drift", "relative", "max_drift", "scale"]
    members += "\"of\": \"" + answers[call.output] + "\", " + rule_mark(String("grad"), len(kept))
    kept.append(g)
    var called = p.call(String("integrate.invariant_drift_vjp"), kept, members, call.in_shapes[y].dims())
    var to_other = -1
    if r.wants(other):
        to_other = p.output(called, place, call.in_shapes[other].dims())
    if r.wants(y):
        r.give(y, called)
    if to_other >= 0:
        r.give(other, to_other)
    if call.output != _RELATIVE:
        r.refuse_answer(False, String("a quantity is not finite at a time of the solution, and has no derivative"))
        return True
    var each = call.out_shape.dims()  # (the sizes' axes: the answer's without the times)
    _ = each.pop(len(each) - 2)
    var size = r.guard.line(r.guard.output(r.n, _SCALE, each))
    var none = r.guard.compare(RULE_EQ, size, r.guard.number(size, Float32(0)))
    var wild = r.bad_answer(False)
    var bad: List[Int] = [wild, none]
    var flag = r.guard.join(bad, 0)
    r.refuse_if(flag, String("a quantity is not finite at a time of the solution, or is 0 at all of them and has no size, and a drift relative to it has no "
                             + "derivative"))
    return True
