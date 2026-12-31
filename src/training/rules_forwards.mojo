# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAYERS OF training WHOSE BACKWARD IS A FUNCTION BESIDE THEM (audit w1097a, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside training's functions since lane w1110e, answered by training/rule_rows_training.mojo): <name>_forward and
<name>_backward, a line a function (autograd/function_rule_companion.mojo), and
  training.embedding_forward   embedding_backward(G, ids, rows of the table)

CARE: `forwards_find` is a pass over a short table, once per function node per session; the programs are built once per binding.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _settings, rule_reads_all
from autograd.function_rule_companion import rule_companion
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_text import rule_row

comptime TRAINING_FORWARD = 8960

#: autograd/function_rule_companion.mojo A LINE
comptime FORWARDS: StaticString = """
training.linear_forward|dc|input,weight|input:0,weight:1|
training.rms_norm_forward|dy|input,weight|input:0,weight:1|
training.residual_dropout|gradient||values:0,residual:1|
layer_norm_forward|dy|input,weight,bias|input:0,weight:1,bias:2|
"""


def forwards_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if name == "training.embedding_forward":
        return TRAINING_FORWARD
    var row = String("")
    return TRAINING_FORWARD if rule_row(FORWARDS, name, row) >= 0 else -1


def forwards_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if forwards_find(name) < 0:
        return String("")
    if name == "training.embedding_forward":
        return String(". Its rule serves weight, the table; input is places in it")
    return String(". Its rule gives gradients with respect to whichever of values, residual, input, weight and bias it takes")


def forwards_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of a layer's forward into `r`; False: no rule for these arguments."""
    if call.output != 0 or call.complex or not rule_reads_all(call):
        return False
    if call.name == "training.embedding_forward":
        return _embedding(call, r)
    var row = String("")
    _ = rule_row(FORWARDS, call.name, row)
    return rule_companion(call, r, row)


def _embedding(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ids = call.array("input")
    var table = call.array("weight")
    if ids < 0 or table < 0 or not call.in_ids[ids] or call.in_shapes[table].ndim != 2:
        return False
    var count = call.in_shapes[ids].count()
    var width = call.in_shapes[table].d[1]
    var which = r.keep_input(ids)
    var g = r.gradient()
    ref p = r.backward
    var rows = p.reshape(g, [count, width])
    var line = p.reshape(which, [count])
    var made = p.call(String("training.embedding_backward"), [rows, line],
                      rule_mark(String("dy"), 0) + ", " + rule_mark(String("ids"), 1) + ", \"vocab\": "
                      + String(call.in_shapes[table].d[0]) + _settings(call, List[String]()), call.in_shapes[table].dims())
    r.give(table, made)
    return True
