# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF utils (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_utils(operation, ask, made)`, the answers of the derivative rules of utils, as autograd/rule_family.mojo asks a
family for them.

  x_prep/rules_sparsefuncs.mojo   utils.sparsefuncs, each the function's own formula (21740)
  x_prep/rules_extmath.mojo       utils.extmath's dense maps (8971), but softmax (special's table: signal/
                                  rules_special_written.mojo) and fast_logdet (decomposition's: rule_rows_logdet.mojo)

WHICH UNIT COMPILES IT: `prepfn`, the one that holds mojolearn.utils.functions.v1 (x_prep/function_rows_utils.mojo); the single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_NONE, FN_EXTENT_PARTS
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_parts import COLUMNS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_PARTS
from autograd.rule_family import RuleFamily, rule_rows_of
from x_prep.rules_extmath import FN_RULE_EXTMATH, fn_extmath_find, fn_extmath_rule, fn_extmath_words
from x_prep.rules_sparsefuncs import columns_find, columns_outputs, columns_state, columns_words


struct UtilsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_extmath_find(name)
        return rule if rule >= 0 else columns_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == COLUMNS_FIRST or rule == FN_RULE_EXTMATH

    @staticmethod
    def words(name: String) raises -> String:
        return columns_words(name) + fn_extmath_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PARTS if rule == COLUMNS_FIRST else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PARTS if rule == COLUMNS_FIRST else FN_EXTENT_NONE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == FN_RULE_EXTMATH

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_extmath_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == COLUMNS_FIRST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        columns_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return columns_state(call, s)


def rule_rows_utils(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of utils' rules to one question of the rule door (module note)."""
    return rule_rows_of[UtilsRules](operation, ask, made)
