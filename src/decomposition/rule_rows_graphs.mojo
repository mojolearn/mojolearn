# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE GRAPH FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_graphs(operation, ask, made)`, the answers of the derivative rules of sparse.csgraph
(decomposition/rules_graphs.mojo, 21700) and of a graph of neighbours (decomposition/rules_neighbours.mojo, 21741), each the
function's own formula, as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `graphfn`, the one that holds mojolearn.graph.functions.v1 (decomposition/function_rows_graph.mojo); the
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import GRAPHS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from decomposition.rules_graphs import graphs_find, graphs_outputs, graphs_state, graphs_words
from decomposition.rules_neighbours import (
    NEIGHBOURS_FIRST, neighbours_find, neighbours_outputs, neighbours_state, neighbours_words,
)


struct GraphRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return graphs_find(name) if name.startswith("sparse.csgraph.") else neighbours_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == GRAPHS_FIRST or rule == NEIGHBOURS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return graphs_words(name) + neighbours_words(name)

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
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == NEIGHBOURS_FIRST:
            neighbours_outputs(call, outputs, dims)
        else:
            graphs_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return neighbours_state(call, s) if rule == NEIGHBOURS_FIRST else graphs_state(call, s)


def rule_rows_graphs(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the graphs' rules to one question of the rule door (module note)."""
    return rule_rows_of[GraphRules](operation, ask, made)
