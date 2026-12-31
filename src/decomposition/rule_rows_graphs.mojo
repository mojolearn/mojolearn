# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE GRAPH FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_graphs(operation, ask, made)`, the answers of the derivative rules of sparse.csgraph
(decomposition/rules_graphs.mojo, 21700), of a graph of neighbours (decomposition/rules_neighbours.mojo, 21741), of the distances to
the rows a search found and the graphs made of them (decomposition/rules_found_rows.mojo, 22303) and of the share
of two rows of counts (decomposition/rules_shared_counts.mojo, 21109), each the
function's own formula, as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `graphfn`, the one that holds mojolearn.graph.functions.v1 (decomposition/function_rows_graph.mojo); the
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import GRAPHS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from decomposition.rules_found_rows import (
    FOUND_ROWS_RULE, found_rows_find, found_rows_outputs, found_rows_state, found_rows_words,
)
from decomposition.rules_graphs import graphs_find, graphs_outputs, graphs_state, graphs_words
from decomposition.rules_neighbours import (
    NEIGHBOURS_FIRST, neighbours_find, neighbours_outputs, neighbours_state, neighbours_words,
)
from decomposition.rules_shared_counts import (
    SHARED_COUNTS_FIRST, shared_counts_find, shared_counts_state, shared_counts_words,
)


struct GraphRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name.startswith("sparse.csgraph."):
            return graphs_find(name)
        var rule = shared_counts_find(name)
        if rule < 0:
            rule = found_rows_find(name)
        return rule if rule >= 0 else neighbours_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == GRAPHS_FIRST or rule == NEIGHBOURS_FIRST or rule == SHARED_COUNTS_FIRST or rule == FOUND_ROWS_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == "spatial.SphericalVoronoi":  # (whose table is this unit's)
            return String(". Its regions are lists of vertices that jump as the points move")
        return graphs_words(name) + neighbours_words(name) + shared_counts_words(name) + found_rows_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return 0 if rule == SHARED_COUNTS_FIRST else RULE_T_PARTS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_NONE if rule == SHARED_COUNTS_FIRST else FN_EXTENT_PARTS

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: the share of counts has no rule then; the others' refusal names the setting)
        return stated_reads_all(call, rule == SHARED_COUNTS_FIRST)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == NEIGHBOURS_FIRST:
            neighbours_outputs(call, outputs, dims)
        elif rule == GRAPHS_FIRST:
            graphs_outputs(call, outputs, dims)
        elif rule == FOUND_ROWS_RULE:
            found_rows_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == SHARED_COUNTS_FIRST:
            return shared_counts_state(call, s)
        if rule == FOUND_ROWS_RULE:
            return found_rows_state(call, s)
        return neighbours_state(call, s) if rule == NEIGHBOURS_FIRST else graphs_state(call, s)


def rule_rows_graphs(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the graphs' rules to one question of the rule door (module note)."""
    return rule_rows_of[GraphRules](operation, ask, made)
