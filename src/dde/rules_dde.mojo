# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF dde.solve_dde's y in y0, args and history_args inside a recorded program: ONE call of dde.solve_dde_vjp with the node's own
arguments and the gradient that reached its answer. The derivative is the discrete adjoint of the steps the solve took (dde/pull_body.mojo;
the derivation is in docs/families/dde.md); both calls take the same steps, so the rule keeps the tensors handed to the node and nothing of the
steps. args and history_args that the trajectories of a batch share get the sum of the rows solve_dde_vjp answers, taken by the session's own
reduction, whose order is the same on every device.

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN: numbers given in the call itself for t_span and t_eval are float64, and reach a rule as
a float32 tensor too (autograd/function_args.mojo `rule_numbers`), so what is no tensor goes as its text.

t_eval has to be given: without it the answer's times are the solver's own steps, which move with what they are asked of. t_span and t_eval
have no gradient, nor have delays, tolerances, terminal and direction given as arrays: a backward that needs one is refused by name. One
trajectory that ended before a time of t_eval answers the times it reached, whose gradient is served (grad_y has y's own columns); a batch
in which one did holds NaN, which the guard refuses in words.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_NULL, JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_absent, rule_named_only, rule_opened

comptime DDE_RULE = 21870
comptime _NOT_FINITE = "a state of the answer is not finite (a trajectory of the batch failed, or a terminal event ended it before a time of t_eval), and has no derivative: ask times every trajectory reaches"
#: y's place among solve_dde's outputs (core/schema/functions/dde.json)
comptime _Y = 1


def dde_rule_find(name: String) -> Int:
    return DDE_RULE if name == "dde.solve_dde" else -1


def dde_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "dde.solve_dde":
        return String(". Its rule serves y at the times of t_eval, which has to be given, and gradients with respect to y0, args and "
                      + "history_args, of a solve without reset and event_times; to differentiate in a delay, give delays as a program that "
                      + "answers one of args; the gradient of a call with dtype='float64' is float64, and is served where the arrays "
                      + "that ask for it are float64 tensors of the session: cast them (Session.to(x, 'float64')), or leave dtype to "
                      + "its default to differentiate it")
    if name == "dde.solve_dde_vjp":
        return String(". It is itself the gradient of dde.solve_dde, and a second derivative of the solve is not offered")
    return String("")


def dde_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    # (the last five may be arrays too: handed on as they were written, no gradient in them)
    var allowed: List[String] = [
        String("y0"), String("args"), String("history_args"), String("t_span"), String("t_eval"), String("delays"), String("rtol"),
        String("atol"), String("terminal"), String("direction"),
    ]
    if call.output != _Y or not rule_named_only(call, allowed):
        return False
    # lane w1463 (lane w1464's hookup): a call with dtype='float64' has its rule where it is a float64 call (its answer a
    # float64 tensor of the session, `RuleCall.wide`); float64 tensors given to a float32 solve, and float32 ones to a
    # float64 solve, have none (`dde_rule_words`)
    if (call.text("dtype", String("")) == "float64") != call.wide:
        return False
    var names: List[String] = [String("y0"), String("args"), String("history_args")]
    var places = List[Int]()
    var wanted = False
    for k in range(3):  # small-loop(the arguments with a gradient)
        places.append(call.array(names[k]))
        wanted = wanted or r.wants(places[k])
    if not wanted:
        return True  # (a time alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    if not (rule_absent(doc, root, "reset") and rule_absent(doc, root, "event_times")):
        return False  # (the backward takes the steps of a solve without resets)
    var timed = json_member(doc, root, "t_eval")
    if timed < 0 or json_kind(doc, timed) == JSON_NULL:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "device" or name == "numeric_mode" or name == "reset" or name == "event_times":
            continue  # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`; the last two are None here)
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
    members += rule_mark(String("grad_y"), len(kept))
    kept.append(given)
    # y is (n, times) or (B, n, times); a gradient holds a row a trajectory
    var y_dims = call.out_shape.dims()
    var batch = len(y_dims) == 3
    var state = List[Int]()
    for k in range(len(y_dims) - 1):  # small-loop(the axes)
        state.append(y_dims[k])
    ref p = r.backward
    var called = p.call(String("dde.solve_dde_vjp"), kept, members, state)
    var bars = List[Int]()
    for k in range(3):  # small-loop(the arguments with a gradient)
        if not r.wants(places[k]):
            bars.append(-1)
            continue
        if k == 0:
            var y0_shape = call.in_shapes[places[k]].dims()
            # (one start shared by a batch of args: the sum of its rows)
            bars.append(p.sum(called, [0]) if batch and len(y0_shape) == 1 else called)
            continue
        var shape = call.in_shapes[places[k]].dims()
        var own = batch and len(shape) == 2
        var count = shape[1] if own else call.in_shapes[places[k]].count()
        var flat: Int
        if not batch:
            flat = p.output(called, k, [count])
        else:
            var rows = p.output(called, k, [y_dims[0], count])
            flat = rows if own else p.sum(rows, [0])
        bars.append(p.reshape(flat, shape))
    for k in range(3):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
