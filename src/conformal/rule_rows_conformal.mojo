# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CONFORMAL INTERVALS (lane w1110d; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_conformal(operation, ask, made)`, the answers of the derivative rules of conformal
(conformal/rules_intervals.mojo, 21106 and 21111), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `meta`, the one that holds the table mojolearn.conformal.functions.v1 (conformal/function_rows_f6a.mojo);
the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from conformal.rules_intervals import CHECKED_INTERVALS, SPLIT_INTERVALS, intervals_find, intervals_state, intervals_words


struct ConformalRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return intervals_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SPLIT_INTERVALS or rule == CHECKED_INTERVALS

    @staticmethod
    def words(name: String) raises -> String:
        return intervals_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a split interval has no rule then; the others' refusal names the setting)
        return stated_reads_all(call, rule == SPLIT_INTERVALS)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return intervals_state(call, s)


def rule_rows_conformal(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the intervals' rules to one question of the rule door (module note)."""
    return rule_rows_of[ConformalRules](operation, ask, made)
