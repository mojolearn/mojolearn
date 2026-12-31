# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF cluster.hierarchy (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_hierarchy(operation, ask, made)`, as autograd/rule_family.mojo asks a family for them.

  hierarchy/rules_heights.mojo   the heights of a linkage's merges (21104)
  hierarchy/rules_trees.mojo     the statistics of a linkage table (21112)
  hierarchy/rules_merges_of_rows.mojo   cluster.ward_tree's and linkage_tree's distances in the rows (22343), whose table is the unit
                                 decomposition's: asked here, beside the heights

WHICH UNIT COMPILES IT: `density`, the one that holds the tables mojolearn.hierarchy.functions.v1 and .trees.v1
(hierarchy/function_rows_hierarchy.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from hierarchy.rules_heights import HEIGHTS_FIRST, heights_find, heights_state, heights_words
from hierarchy.rules_merges_of_rows import (
    ROW_MERGES_RULE, row_merges_find, row_merges_outputs, row_merges_state, row_merges_words,
)
from hierarchy.rules_trees import TREES_FIRST, trees_find, trees_state, trees_words


struct HierarchyRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("cluster.hierarchy."):
            return row_merges_find(name)
        var rule = heights_find(name)
        return rule if rule >= 0 else trees_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == HEIGHTS_FIRST or rule == TREES_FIRST or rule == ROW_MERGES_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return heights_words(name) + trees_words(name) + row_merges_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a linkage has no rule then; a statistic's refusal names the setting)
        return stated_reads_all(call, rule != TREES_FIRST)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == ROW_MERGES_RULE:
            row_merges_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == ROW_MERGES_RULE:
            return row_merges_state(call, s)
        return heights_state(call, s) if rule == HEIGHTS_FIRST else trees_state(call, s)


def rule_rows_hierarchy(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the hierarchies' rules to one question of the rule door (module note)."""
    return rule_rows_of[HierarchyRules](operation, ask, made)
