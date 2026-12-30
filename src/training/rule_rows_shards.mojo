# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SUMS OF SHARDS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_shards(operation, ask, made)`, the answers of the derivative rules of cross_vendor.ordered_fold and
parallel_training.ordered_sum_gradients (training/rules_shards.mojo, 21742), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `meta`, the one that holds mojolearn.cross_vendor.functions.v1 (training/function_rows_p1c.mojo); the
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from training.rules_shards import SHARDS_FIRST, shards_find, shards_state, shards_words


struct ShardRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return shards_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SHARDS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return shards_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return shards_state(call, s)


def rule_rows_shards(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the shards' rules to one question of the rule door (module note)."""
    return rule_rows_of[ShardRules](operation, ask, made)
