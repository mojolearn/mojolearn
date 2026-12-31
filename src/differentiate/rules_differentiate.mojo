# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF differentiate.derivative, jacobian AND hessian in x and args inside a recorded program: ONE call of
differentiate.difference_vjp with the node's own program, x and args and the gradient that reached the answer (df, or ddf). It answers the gradients in
x's and in args' own shapes, broadcast axes summed, so the rule adds nothing to it.

WHAT IS DIFFERENTIATED is the derivative the answer approximates, not the stencil: f'' for f', by the program's exact second derivatives
(differentiate/exact_body.mojo); a Hessian's third derivatives by the Hessian's own formula over the program's exact first ones, so its steps and
tolerances are handed on. The other fields (error, status, the counts) have no gradient, nor have initial_step and step_direction.
difference_vjp has a rule of its own in the gradient it is given (`_product_rule`).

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
comptime PRODUCT_RULE = 21893
comptime _NOT_FINITE = "a value of the answer is not finite (its status is -3), and has no derivative: the function is not finite at a point of the stencil; take a shorter initial_step"
#: the derivatives' place among the outputs (core/schema/functions/differentiate.json: success, status, then df or ddf)
comptime _DF = 2


def differentiate_rule_find(name: String) -> Int:
    if name == "differentiate.derivative":
        return DERIVATIVE_RULE
    if name == "differentiate.jacobian":
        return JACOBIAN_RULE
    if name == "differentiate.hessian":
        return HESSIAN_RULE
    return PRODUCT_RULE if name == "differentiate.difference_vjp" else -1


def differentiate_rule_holds(rule: Int) -> Bool:
    return rule >= DIFFERENTIATE_RULE and rule <= PRODUCT_RULE


def differentiate_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "differentiate.difference_vjp":
        return String(". Its rule serves grad, for of='derivative' without preserve_shape; its gradient in x or args would be a third derivative of the function")
    if differentiate_rule_find(name) >= 0:
        return String(". Its rule serves the derivatives, in x and args; the error, the counts and the steps have none")
    if name == "differentiate.check_gradient":
        return String(". It answers how far two forms of one derivative are apart: rounding has no derivative")
    return String("")


def _of_hessian_alone(name: String) -> Bool:
    """Whether an argument says how a Hessian is approximated, which difference_vjp reads of a Hessian alone."""
    return name == "tolerances" or name == "maxiter" or name == "order" or name == "initial_step" or name == "step_factor"


def _product_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """difference_vjp in the gradient it is given. Its answer is linear in it: grad_x = sum_e g_e d(df_e)/dx, so with w the gradient in grad_x, that in g_e
    is d(df_e)/dx times the w of the x that element e reads; grad_args likewise, summed over the program's inputs. Every d(df_e)/dx and
    d(df_e)/dargs at once is one more call of the function: with x and args written out over the whole grid no number is read twice, and a
    gradient of ones answers each element's own."""
    var allowed: List[String] = [String("x"), String("args"), String("grad")]
    if call.truth("preserve_shape", False) or call.text("of", "derivative") != "derivative" or not rule_named_only(call, allowed):
        return False
    var x_at = call.array("x")
    var args_at = call.array("args")
    var grad_at = call.array("grad")
    if x_at < 0 or grad_at < 0 or call.output > 1:
        return False
    if not r.wants(grad_at):
        return True  # (x or args alone asks for a gradient: refused by its name)
    if grad_at == x_at or grad_at == args_at:
        return False  # (one tensor given as the gradient and as x or args: the rule has a part of its derivative)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var bytes = List[UInt8]()
    json_write(doc, json_member(doc, root, "f"), bytes)
    var grid = call.in_shapes[grad_at].dims()
    var x = r.keep_input(x_at)
    var args = r.keep_input(args_at) if args_at >= 0 else -1
    var given = r.gradient()
    ref p = r.backward
    var kept: List[Int] = [p.add(x, p.full(grid, Float32(0)))]
    var members = String("\"f\": ") + String(from_utf8=Span(bytes)) + ", " + rule_mark(String("x"), 0) + ", "
    var own = List[Int]()    # args' shape with an axis for each of the grid's
    var spread = List[Int]()  # and written out over it
    if args >= 0:
        var dims = call.in_shapes[args_at].dims()
        own.append(dims[0] if len(dims) > 0 else 1)
        for _ in range(len(grid) - max(len(dims) - 1, 0)):  # small-loop(the axes)
            own.append(1)
        for k in range(1, len(dims)):  # small-loop(the axes)
            own.append(dims[k])
        spread.append(own[0])
        for k in range(len(grid)):  # small-loop(the axes)
            spread.append(grid[k])
        kept.append(p.add(p.reshape(args, own), p.full(spread, Float32(0))))
        members += rule_mark(String("args"), 1) + ", "
    members += rule_mark(String("grad"), len(kept))
    kept.append(p.full(grid, Float32(1)))
    var slopes = p.call(String("differentiate.difference_vjp"), kept, members, grid)
    if call.output == 1:
        slopes = p.output(slopes, 1, spread)
        given = p.reshape(given, own)
    var moved = p.mul(slopes, given)
    r.give(grad_at, moved)  # (an axis of args' inputs in front is summed by `give`)
    r.refuse_answer(False, String("a value of the answer is not finite, and has no derivative: a second derivative of the function is not finite at x"))
    return True


def differentiate_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    if rule == PRODUCT_RULE:
        return _product_rule(call, r, arguments)
    var allowed: List[String] = [String("x"), String("args"), String("initial_step"), String("step_direction")]
    if call.output != _DF or not rule_named_only(call, allowed):
        return False
    var x_at = call.array("x")
    var args_at = call.array("args")
    if x_at < 0:
        return False
    if not (r.wants(x_at) or r.wants(args_at)):
        return True  # (a step alone asks for a gradient: refused by its name)
    var step_at = call.array("initial_step")
    var side_at = call.array("step_direction")
    if (r.wants(step_at) and (step_at == x_at or step_at == args_at)) or (r.wants(side_at) and (side_at == x_at or side_at == args_at)):
        return False  # (one tensor given as a step and as x or args: refused as a step alone is)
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
