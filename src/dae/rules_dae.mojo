# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF dae.solve_dae's y AND OF A CONSISTENT START inside a recorded program, in y0, yp0 and args: ONE call each, of
dae.solve_dae_vjp or dae.consistent_initial_conditions_vjp, with the node's own arguments and the gradient that reached the
answer. The first is the discrete adjoint of the steps the solve took (dae/pull_body.mojo), the second the implicit function rule of
the start (dae/start_body.mojo); docs/families/dae.md derives both. The rule keeps the tensors the call was given and nothing of its
steps, which the backward takes again: the same call takes the same steps on every device.

args are shared by the states of a batch, so their gradient is the sum of the rows the product answers, by the session's own
reduction. THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN (sde/rules_sde.mojo says why).

A solve with events is served for its y at t_eval where every time was reached: the events change no step. t_span and t_eval have no
gradient here and are refused by name, as an answer that is not finite is by the guard.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_absent, rule_named_only, rule_opened

comptime DAE_RULE = 21860
comptime DAE_START_RULE = 21861
comptime _NOT_FINITE = "the solve did not reach every time with finite states, and has no derivative there"
comptime _Y = 1  # the place of y among solve_dae's answers


def dae_rule_find(name: String) -> Int:
    if name == "dae.solve_dae":
        return DAE_RULE
    return DAE_START_RULE if name == "dae.consistent_initial_conditions" else -1


def dae_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "dae.solve_dae":
        return String(". Its rule serves the answer y, in y0, yp0 and args; a batch of states needs t_eval, and with events t_eval must be "
                      + "reached whole; the times t_span and t_eval have no gradient")
    if name == "dae.consistent_initial_conditions":
        return String(". Its rule serves y0, yp0 and args; t0 is a number and the mass a constant")
    if name == "dae.solve_dae_vjp" or name == "dae.consistent_initial_conditions_vjp":
        return String(". It is itself a gradient, and a second derivative of the solve is not offered")
    return String("")


def _handed(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, left: List[String], mut members: String,
            mut kept: List[Int]) raises -> Bool:
    """The node's arguments but `left`, as members of the call the rule makes: a tensor kept, everything else its text. False: an
    argument no text says."""
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        var skipped = False
        for e in range(len(left)):  # small-loop(the few names the product does not take)
            skipped = skipped or name == left[e]
        if skipped:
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
    return True


def _given_back(call: RuleCall, mut r: RuleBuild, function: String, kept: List[Int], members: String, y0_at: Int) raises:
    """The product's call, and its three answers to y0, yp0 and args."""
    var y0_dims = call.in_shapes[y0_at].dims()
    var yp0_at = call.array("yp0")
    var args_at = call.array("args")
    ref p = r.backward
    var y0_bar = p.call(function, kept, members, y0_dims)
    var yp0_bar = -1
    var args_bar = -1
    if r.wants(yp0_at):
        yp0_bar = p.output(y0_bar, 1, y0_dims)
    if r.wants(args_at):
        var count = call.in_shapes[args_at].count()
        var flat: Int
        if len(y0_dims) == 2:
            var rows = p.output(y0_bar, 2, [y0_dims[0], count])
            flat = p.sum(rows, [0])
        else:
            flat = p.output(y0_bar, 2, [count])
        args_bar = p.reshape(flat, call.in_shapes[args_at].dims())
    r.give(y0_at, y0_bar)
    if yp0_bar >= 0:
        r.give(yp0_at, yp0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))


def dae_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var allowed: List[String] = ["t_span", "y0", "yp0", "t_eval", "args", "terminal", "direction"]
    var y0_at = call.array("y0")
    if y0_at < 0 or not rule_named_only(call, allowed):
        return False
    if not (r.wants(y0_at) or r.wants(call.array("yp0")) or r.wants(call.array("args"))):
        return True  # (a time alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    if rule == DAE_START_RULE:
        if call.output > 1 or not _handed(call, r, doc, root, ["device", "numeric_mode"], members, kept):
            return False
        # the gradient that reached one half of the pair, and zeros for the other
        var given = r.gradient()
        var none = r.backward.full(call.in_shapes[y0_at].dims(), Float32(0))
        members += rule_mark(String("grad_y"), len(kept)) + ", "
        kept.append(given if call.output == 0 else none)
        members += rule_mark(String("grad_yp"), len(kept))
        kept.append(none if call.output == 0 else given)
        _given_back(call, r, String("dae.consistent_initial_conditions_vjp"), kept, members, y0_at)
        return True
    var times = call.array("t_eval")
    if call.output != _Y:
        return False
    if times < 0 and (call.in_shapes[y0_at].ndim != 1 or not rule_absent(doc, root, "events")):
        return False
    var dims = call.out_shape.dims()
    if times >= 0 and dims[len(dims) - 1] != call.in_shapes[times].count():
        return False  # (an event ended the solve before the last time)
    # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
    if not _handed(call, r, doc, root, ["events", "terminal", "direction", "dense_output", "device", "numeric_mode"], members, kept):
        return False
    var given = r.gradient()
    members += rule_mark(String("grad_y"), len(kept))
    kept.append(given)
    _given_back(call, r, String("dae.solve_dae_vjp"), kept, members, y0_at)
    return True
