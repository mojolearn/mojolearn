# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COUNT THAT A CALL'S OWN RECORD HOLDS AND NO SHAPE SHOWS (autograd/rule_door.mojo RULE_OP_EXTENT; the kind
FN_EXTENT_DET of autograd/function_node_words.mojo: "the family reads the record"): how many groups a test told apart, how many
evaluations a search made. A rule whose program is written for that many of them asks here, and reads the answer as
`RuleCall.extent`; it is part of what the node's gradient is bound with. A leaf of the kit: it imports no family.

CARE: once per recorded call of a node with such a rule: compares of a few names, and one host word. State: none. Unsafe memory
operations: none of its own (`rule_record_names`, `rule_record_outs` read the session's lists in place)."""
from autograd.rule_door import RuleAsk, rule_record_names, rule_record_outs
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.result_store import result_at


def rule_record_count(ask: RuleAsk, name: String) raises -> Int:
    """The whole number that visible output `name` of the call holds; 0 where the call does not say one on the host."""
    ref names = rule_record_names(ask)[]
    ref outs = rule_record_outs(ask)[]
    for k in range(min(len(names), len(outs))):  # small-loop(the call's outputs: name compares only)
        if names[k] != name or outs[k].result == 0:
            continue
        ref field = result_at(outs[k].result)[].arrays[outs[k].field]
        if field.on_device() or (field.dtype != MEMBER_I32 and field.dtype != MEMBER_I64) or len(field.data) < 4:
            return 0
        var count = 0
        for b in range(4):  # small-loop(the low bytes of one word: a count is far below 2^31)
            count |= Int(field.data[b]) << (8 * b)
        return count
    return 0
