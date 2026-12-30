# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF sde.sdeint in y0 and args inside a recorded program: ONE call of sde.sdeint_vjp with the node's own arguments and
the gradient that reached its answer. The derivative is the discrete adjoint of the steps the solve took (sde/step_body.mojo
`sd_pull`; the derivation is docs/families/sde.md's), on the same Brownian path, which both calls ask of the same seed: the rule keeps
y0, ts and args and nothing of the noise or the states. args are shared by the paths, so their gradient is the sum of the rows
sdeint_vjp answers, taken by the session's own reduction, whose order is the same on every device.

ts has no gradient (the path is a function of its ends): a backward that needs one is refused by its name. So is a solve whose
answer is not finite, by the guard.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_STRING, JsonDoc, json_kind, json_member, json_string
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from optimize.rule_arguments import (
    rule_absent, rule_named_only, rule_objective, rule_opened, rule_option, rule_program_of, rule_quoted, rule_truth,
)

comptime SDE_RULE = 21850
comptime _NOT_FINITE = "a path of the solve is not finite, and has no derivative: take a shorter dt"


def sde_rule_find(name: String) -> Int:
    return SDE_RULE if name == "sde.sdeint" else -1


def sde_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sde.sdeint":
        return String(". Its rule serves y0 and args; the times ts have no gradient, since the Brownian path is a function of their ends")
    if name == "sde.sdeint_vjp":
        return String(". It is itself the gradient of sde.sdeint, and a second derivative of the solve is not offered")
    return String("")


def sde_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var allowed: List[String] = [String("y0"), String("ts"), String("args")]
    if call.output != 0 or not rule_named_only(call, allowed):
        return False
    for i in range(len(call.in_ids)):  # small-loop(the node's inputs)
        if call.in_ids[i]:
            return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var drift = rule_program_of(doc, root, "f")
    var spread = rule_program_of(doc, root, "g")
    if drift.byte_length() == 0 or spread.byte_length() == 0:
        return False
    var y0_at = call.array("y0")
    var ts_at = call.array("ts")
    var args_at = call.array("args")
    if y0_at < 0 or ts_at < 0:
        return False
    # the node's own settings, as they were written
    var members = String("\"f\": ") + rule_objective(String(""), drift) + ", \"g\": " + rule_objective(String(""), spread)
    var words: List[String] = [String("noise_type"), String("sde_type"), String("method")]
    for k in range(len(words)):  # small-loop(the settings that are texts)
        if rule_absent(doc, root, words[k]):
            continue
        var at = json_member(doc, root, words[k])
        if json_kind(doc, at) != JSON_STRING:
            return False
        members += ", \"" + words[k] + "\": " + rule_quoted(json_string(doc, at))
    var numbers: List[String] = [String("dt"), String("rtol"), String("atol"), String("dt_min"), String("levy_steps"),
                                 String("random_state")]
    for k in range(len(numbers)):  # small-loop(the settings that are numbers)
        if not rule_option(doc, root, numbers[k], members):
            return False
    if rule_truth(doc, root, "adaptive"):
        members += ", \"adaptive\": true"
    members += ", " + rule_mark(String("y0"), 0) + ", " + rule_mark(String("ts"), 1) + ", " + rule_mark(String("grad_ys"), 2)
    if args_at >= 0:
        members += ", " + rule_mark(String("args"), 3)
    var of_args = r.wants(args_at)
    if not (r.wants(y0_at) or of_args):
        return True  # (ts alone asks for a gradient: refused by its name)
    var start = r.keep_input(y0_at)
    var times = r.keep_input(ts_at)
    var shared = -1
    if args_at >= 0:
        shared = r.keep_input(args_at)
    var given = r.gradient()
    var y0_bar = -1
    var args_bar = -1
    ref p = r.backward
    var values: List[Int] = [start, times, given]
    if shared >= 0:
        values.append(shared)
    var y0_dims = call.in_shapes[y0_at].dims()
    y0_bar = p.call(String("sde.sdeint_vjp"), values, members, y0_dims)
    if of_args:
        var count = call.in_shapes[args_at].count()
        var flat: Int
        if len(y0_dims) == 2:
            var rows = p.output(y0_bar, 1, [y0_dims[0], count])
            flat = p.sum(rows, [0])
        else:
            flat = p.output(y0_bar, 1, [count])
        args_bar = p.reshape(flat, call.in_shapes[args_at].dims())
    r.give(y0_at, y0_bar)
    if args_bar >= 0:
        r.give(args_at, args_bar)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True
