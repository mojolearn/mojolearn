# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE LINEAR MODELS' FUNCTIONS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_linear(operation, ask, made)`, the answers of the derivative rules of
the functions whose table is x_linear/function_rows_linear_model.mojo's (x_linear/rules_isotonic.mojo), as
autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `linear`, the one that holds the table mojolearn.linear_model.functions.v1; the single library calls it
from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from x_linear.rules_isotonic import ISOTONIC_FIRST, isotonic_find, isotonic_state, isotonic_words


struct LinearModelRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return isotonic_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == ISOTONIC_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return isotonic_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return True  # (its statement reads the call's numbers itself)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return isotonic_state(call, s)


def rule_rows_linear(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the linear models' rules to one question of the rule door (module note)."""
    return rule_rows_of[LinearModelRules](operation, ask, made)
