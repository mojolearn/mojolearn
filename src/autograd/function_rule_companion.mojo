# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FORWARD WHOSE BACKWARD IS A FUNCTION OF THE LIBRARY BESIDE IT (audit w1097a; a module of its own since lane w1110e; AGENTS.md
"Where a body lives"): neuralops.gcn_conv and gcn_conv_backward, a layer's <name>_forward and <name>_backward. The backward function
takes the incoming gradient, the forward's own arrays and settings, and answers a gradient an argument. An argument it answers none
for (an edge's weight) is refused by its name. Read by the rules of training's layers (training/rules_forwards.mojo) and of
neuralops' (neuralops/rules_networks.mojo), each with a table of its own.

A LINE of such a table: the forward | what its backward calls the incoming gradient | the arrays the backward takes too |
argument:output of the backward, a gradient each | the argument whose presence the backward's `bias` says (empty: it has no such
setting)

CARE: runs when a rule is bound, once per node and set of shapes; the loops are over a layer's arrays. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_calls import _settings
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_text import rule_cut


def rule_companion(call: RuleCall, mut r: RuleBuild, row: String) raises -> Bool:
    """The programs of the forward whose line is `row`; False: no rule for these arguments."""
    var columns = rule_cut(row, ord("|"))
    var kept = List[Int]()
    var names = List[String]()
    var taken = rule_cut(columns[2], ord(","))
    for k in range(len(taken)):  # small-loop(a layer's arrays: at most five)
        var i = call.array(taken[k]) if taken[k].byte_length() > 0 else -1
        if i >= 0:
            kept.append(r.keep_input(i))
            names.append(taken[k].copy())
    var g = r.gradient()
    ref p = r.backward
    var members = rule_mark(columns[1], 0)
    var args: List[Int] = [g]
    for k in range(len(kept)):  # small-loop(as above)
        members += ", " + rule_mark(names[k], len(args))
        args.append(kept[k])
    var answers = rule_cut(columns[3], ord(","))
    # an argument that has a gradient and was given as None is no setting of the backward, whose `bias` says it
    var without: List[String] = [String("out")]
    for k in range(len(answers)):  # small-loop(as above)
        without.append(rule_cut(answers[k], ord(":"))[0].copy())
    members += _settings(call, without)
    if columns[4].byte_length() > 0:
        members += String(", \"bias\": ") + ("true" if call.array(columns[4]) >= 0 else "false")
    var cut = call.name.rfind("_forward")
    var path = (String(call.name[byte=:cut]) if cut > 0 else call.name.copy()) + "_backward"
    var called = -1
    for k in range(len(answers)):  # small-loop(as above)
        var parts = rule_cut(answers[k], ord(":"))
        var i = call.array(parts[0])
        if i < 0:
            if k == 0:
                return False
            continue
        var dims = call.in_shapes[i].dims()
        if k == 0:  # (the first argument's gradient is the call's first answer)
            called = p.call(path, args, members, dims)
            r.give(i, called)
        elif r.wants(i):
            var one = p.output(called, atol(parts[1]), dims)
            r.give(i, one)
    return True
