# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE LINEAR MODELS' FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_linear(operation, ask, made)`, the answers of the derivative rules of
the linear models' functions, as autograd/rule_family.mojo asks a family for them.

  x_linear/rules_isotonic.mojo        the isotonic fit (20901)
  x_linear/rules_least_squares.mojo   the matching pursuits and the ridge (21108)
  x_linear/rules_paths.mojo           the penalized paths, svm.l1_min_c (21789)

WHICH UNIT COMPILES IT: `linear`, the one that holds the tables mojolearn.linear_model.functions.v1
(x_linear/function_rows_linear_model.mojo) and mojolearn.linear_model.omp.v1 (x_linear/function_rows_linext.mojo); the single
library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from x_linear.rules_isotonic import ISOTONIC_FIRST, isotonic_find, isotonic_state, isotonic_words
from x_linear.rules_least_squares import (
    LEAST_SQUARES_FIRST, least_squares_find, least_squares_state, least_squares_words,
)
from x_linear.rules_paths import PATHS_OF_FITS, fit_paths_find, fit_paths_outputs, fit_paths_state, fit_paths_words


struct LinearModelRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = isotonic_find(name)
        if rule < 0:
            rule = least_squares_find(name)
        return rule if rule >= 0 else fit_paths_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == ISOTONIC_FIRST or rule == LEAST_SQUARES_FIRST or rule == PATHS_OF_FITS

    @staticmethod
    def words(name: String) raises -> String:
        return isotonic_words(name) + least_squares_words(name) + fit_paths_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (the isotonic fit's statement reads the call's numbers itself; a pursuit or a ridge has no rule for a setting given as
        # a tensor; a path's refusal names it)
        return rule == ISOTONIC_FIRST or stated_reads_all(call, rule == LEAST_SQUARES_FIRST)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == PATHS_OF_FITS:
            fit_paths_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == PATHS_OF_FITS:
            return fit_paths_state(call, s)
        return isotonic_state(call, s) if rule == ISOTONIC_FIRST else least_squares_state(call, s)


def rule_rows_linear(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the linear models' rules to one question of the rule door (module note)."""
    return rule_rows_of[LinearModelRules](operation, ask, made)
