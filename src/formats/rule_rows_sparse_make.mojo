# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CONSTRUCTIONS OF sparse (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo
THE RULE INTERFACE): `rule_rows_sparse_make(operation, ask, made)`, the answers of the derivative rules of
formats/rules_sparse_make.mojo (each the function's own formula, 21650), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `sparsemake`, the one that holds mojolearn.sparse_make.functions.v1; the single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import SPARSE_MAKE_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from formats.rules_sparse_make import make_find, make_state, make_words


struct SparseMakeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return make_find(name) if name.startswith("sparse.") else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SPARSE_MAKE_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return make_words(name)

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
        return make_state(call, s)


def rule_rows_sparse_make(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the constructions' rules to one question of the rule door (module note)."""
    return rule_rows_of[SparseMakeRules](operation, ask, made)
