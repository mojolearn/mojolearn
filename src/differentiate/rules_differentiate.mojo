# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF differentiate.derivative, jacobian AND hessian in x and args inside a recorded program: ONE call of
differentiate.difference_vjp with the node's own program, x and args and the gradient that reached the answer (df, or ddf). It answers the gradients in
x's and in args' own shapes, broadcast axes summed, so the rule adds nothing to it.

WHAT IS DIFFERENTIATED is the derivative the answer approximates, not the stencil: f'' for f', by the program's exact second derivatives
(differentiate/exact_body.mojo); a Hessian's third derivatives by the Hessian's own formula over the program's exact first ones, so its steps and
tolerances are handed on. The other fields (error, status, the counts) have no gradient, nor have initial_step and step_direction.

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN: numbers given in the call itself are float64, and reach a rule as a float32 tensor too
(autograd/function_args.mojo `rule_numbers`), so what is no tensor goes as its text.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime DIFFERENTIATE_RULE = 21890
comptime DERIVATIVE_RULE = 21890
comptime JACOBIAN_RULE = 21891
comptime HESSIAN_RULE = 21892
comptime _NOT_FINITE = "a value of the answer is not finite (its status is -3), and has no derivative: the function is not finite at a point of the stencil; take a shorter initial_step"
#: the derivatives' place among the outputs (core/schema/functions/differentiate.json: success, status, then df or ddf)
comptime _DF = 2


def differentiate_rule_find(name: String) -> Int:
    if name == "differentiate.derivative":
        return DERIVATIVE_RULE
    if name == "differentiate.jacobian":
        return JACOBIAN_RULE
    return HESSIAN_RULE if name == "differentiate.hessian" else -1


def differentiate_rule_holds(rule: Int) -> Bool:
    return rule >= DIFFERENTIATE_RULE and rule <= HESSIAN_RULE


def differentiate_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if differentiate_rule_find(name) >= 0:
        return String(". Its rule serves the derivatives (") + ("ddf" if name == "differentiate.hessian" else "df") + ") in x and args; the error, the counts and the steps have none"
    if name == "differentiate.difference_vjp":
        return String(". It is itself the gradient of a derivative, and a further one is not offered")
    if name == "differentiate.check_gradient":
        return String(". It answers how far two forms of one derivative are apart: rounding has no derivative")
    return String("")


def _of_hessian_alone(name: String) -> Bool:
    """Whether an argument says how a Hessian is approximated, which difference_vjp reads of a Hessian alone."""
    return name == "tolerances" or name == "maxiter" or name == "order" or name == "initial_step" or name == "step_factor"


def differentiate_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var allowed: List[String] = [String("x"), String("args"), String("initial_step"), String("step_direction")]
    if call.output != _DF or not rule_named_only(call, allowed):
        return False
    var x_at = call.array("x")
    var args_at = call.array("args")
    if x_at < 0:
        return False
    if not (r.wants(x_at) or r.wants(args_at)):
        return True  # (a step alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("\"of\": \"") + ("derivative" if rule == DERIVATIVE_RULE else ("jacobian" if rule == JACOBIAN_RULE else "hessian")) + "\", "
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name == "callback" or name == "step_direction":
            continue  # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
        if rule != HESSIAN_RULE and _of_hessian_alone(name):
            continue
        var at = json_item(doc, root, k)
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False  # (a setting given as a tensor)
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                members += rule_mark(name, len(kept)) + ", "
                kept.append(r.keep_input(which))
                continue
        var bytes = List[UInt8]()
        json_write(doc, at, bytes)
        members += String("\"") + name + "\": " + String(from_utf8=Span(bytes)) + ", "
    var given = r.gradient()
    members += rule_mark(String("grad"), len(kept))
    kept.append(given)
    ref p = r.backward
    var x_bar = p.call(String("differentiate.difference_vjp"), kept, members, call.in_shapes[x_at].dims())
    var args_bar = -1
    if r.wants(args_at):
        args_bar = p.output(x_bar, 1, call.in_shapes[args_at].dims())
    r.give(x_at, x_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
