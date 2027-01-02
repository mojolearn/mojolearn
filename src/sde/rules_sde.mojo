# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF sde.sdeint in y0 and args inside a recorded program: ONE call of sde.sdeint_vjp with the node's own arguments and
the gradient that reached its answer. The derivative is the discrete adjoint of the steps the solve took (sde/step_body.mojo
`sd_pull`; the derivation is in docs/families/sde.md), on the same Brownian path, which both calls ask of the same seed: the rule keeps
the tensors y0, ts and args and nothing of the noise or the states. args are shared by the paths, so their gradient is the sum of the
rows sdeint_vjp answers, taken by the session's own reduction, whose order is the same on every device.

THE ARGUMENTS ARE HANDED ON AS THEY WERE WRITTEN: numbers given for ts in the call itself are float64, and reach a rule as a float32
tensor too (autograd/function_args.mojo `rule_numbers`), whose nearest ticks could be others; so what is no tensor goes as its text.

ts has no gradient (the path is a function of its ends): a backward that needs one is refused by its name. So is a solve whose
answer is not finite, by the guard.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import rule_named_only, rule_opened

comptime SDE_RULE = 21850
comptime NETWORK_RULE = 21851
comptime _NOT_FINITE = "a path of the solve is not finite, and has no derivative: take a shorter dt"


def sde_rule_find(name: String) -> Int:
    if name == "kinetics.simulate_network":
        return NETWORK_RULE
    return SDE_RULE if name == "sde.sdeint" else -1


def sde_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sde.sdeint":
        return String(". Its rule serves y0 and args; the times ts have no gradient, since the Brownian path is a function of their ends; a solve "
                      + "with jumps has none, since moving a rate moves the times of the jumps and a path is not continuous in them; "
                      + "and the gradient of a call with dtype='float64' is float64, and is served where the arrays that ask for it are float64 "
                      + "tensors of the session: cast them (Session.to(x, 'float64')), or leave dtype to its default to differentiate it")
    if name == "kinetics.simulate_network":
        return String(". A path of counts has no derivative in the rates: it stays as it is until a reaction fires at another time or another one fires, "
                      + "and then it jumps. The gradient of an expectation is estimated instead: ask return_score=True, and weigh what is averaged by "
                      + "exp(log_ratio), whose gradient in the rates is the score; detach ys. The counts y0 and the times ts have no gradient")
    if name == "sde.sdeint_vjp":
        return String(". It is itself the gradient of sde.sdeint, and a second derivative of the solve is not offered")
    return String("")


def sde_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var allowed: List[String] = [String("y0"), String("ts"), String("args")]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    # lane w1463 (lane w1464's hookup): a call with dtype='float64' has its rule where it is a float64 call
    # (`RuleCall.wide`; `sde_rule_words`)
    if (call.text("dtype", String("")) == "float64") != call.wide:
        return False
    var y0_at = call.array("y0")
    var args_at = call.array("args")
    var of_args = r.wants(args_at)
    if not (r.wants(y0_at) or of_args):
        return True  # (ts alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var members = String("")
    var kept = List[Int]()  # the tensors handed on, in the order of the call's inputs
    for k in range(json_count(doc, root)):  # small-loop(the node's arguments)
        var name = doc.names[root][k].copy()
        if name == "full_output" or name == "device" or name == "numeric_mode":  # (lane w1463: dtype is handed on)
            continue  # (the device is the program's own word: autograd/function_rule_kit.mojo `RuleProgram.tail`)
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
        var written = String(from_utf8=Span(bytes))
        if name == "jump_rate" or name == "jump_effect":
            if written != "null":
                return False  # (a path with jumps: `sde_rule_words`)
            continue
        members += String("\"") + name + "\": " + written + ", "
    var given = r.gradient()
    members += rule_mark(String("grad_ys"), len(kept))
    kept.append(given)
    # ys is (times, d) or (times, paths, d), and y0 the same less its first axis
    var y0_dims = List[Int]()
    var ys_dims = call.out_shape.dims()
    for k in range(1, len(ys_dims)):  # small-loop(the axes)
        y0_dims.append(ys_dims[k])
    var args_bar = -1
    ref p = r.backward
    var y0_bar = p.call(String("sde.sdeint_vjp"), kept, members, y0_dims)
    if of_args:
        var count = call.in_shapes[args_at].count()
        var flat: Int
        if len(y0_dims) == 2:
            var rows = p.output(y0_bar, 1, [y0_dims[0], count])
            flat = p.sum(rows, [0])
        else:
            flat = p.output(y0_bar, 1, [count])
        args_bar = p.reshape(flat, call.in_shapes[args_at].dims())
    if y0_at >= 0:
        r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def network_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """kinetics.simulate_network's log_ratio, its second output: log L(rates) - log L(the rates the paths were drawn at), 0 there, whose gradient is the
    scores the same call answered: sum over times and paths of the gradient that reached it times the score. So with mean(f(ys) exp(log_ratio)) the
    backward gives the score-function estimator of the gradient of E[f], the draws held. Nothing is simulated again. False for every other output:
    a path is no continuous function of the rates (`sde_rule_words`)."""
    if call.output != 1:
        return False
    var allowed: List[String] = [String("reactants"), String("products"), String("rates"), String("y0"), String("ts"), String("law_species")]
    if not rule_named_only(call, allowed):
        return False
    var rates_at = call.array("rates")
    if not r.wants(rates_at):
        return True  # (the counts or the times alone ask for one: refused by name)
    var count = call.in_shapes[rates_at].count()
    var dims = call.out_shape.dims()
    var cells = call.out_shape.count()
    dims.append(count)
    var scores = r.keep_output(2, dims)
    var given = r.gradient()
    ref p = r.backward
    var row = p.reshape(given, [1, cells])
    var table = p.reshape(scores, [cells, count])
    var sum = p.matmul(row, table)
    var answer = p.reshape(sum, call.in_shapes[rates_at].dims())
    r.give(rates_at, answer)
    return True
