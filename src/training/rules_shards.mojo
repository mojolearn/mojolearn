# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SUMS OF SHARDS AS THEIR OWN FORMULA (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; with the
functions since lane w1110b, answered by training/rule_rows_shards.mojo):
  cross_vendor.ordered_fold, parallel_training.ordered_sum_gradients   the sum of the shards (and the prefix)

CARE: once per node, output and set of shapes; the loop is over a call's shards. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_beside

#: the rule's number, among those that read a matrix by its parts (autograd/function_rule_parts.mojo COLUMNS_FIRST is 21740)
comptime SHARDS_FIRST = 21742


def shards_find(name: String) -> Int:
    return SHARDS_FIRST if name == "cross_vendor.ordered_fold" or name == "parallel_training.ordered_sum_gradients" else -1


def shards_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves the numbers of the shards") if shards_find(name) >= 0 else String("")


def shards_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    var fold = call.name == "cross_vendor.ordered_fold"
    var parts = s.items(String("gradients") if fold else String("parts"))
    var each = 1  # the tensors of one shard
    var which = 0
    if not fold:
        var told = call.whole_list("shard_tensors")
        if len(told) > 0:
            each = told[0]
        which = call.output - 1  # (one output in parts, a tensor each)
    elif call.output != 0:
        return -1
    if which < 0 or each < 1 or which >= each or len(parts) % each != 0:
        return -1
    var made = -1
    if fold and s.arg(String("prefix")) >= 0:
        made = s.p.line(s.arg(String("prefix")))
    var k = which
    while k < len(parts):  # small-loop(the shards)
        var one = s.p.line(parts[k])
        if s.p.shapes[one].count() != call.out_shape.count():
            return -1
        made = one if made < 0 else s.p.add(made, one)
        k += each
    return stated_beside(s, made)  # (a shard's other tensors do not move this one's sum)
