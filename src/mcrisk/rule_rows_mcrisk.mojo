# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SIMULATED PATHS AND PRICES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_mcrisk(operation, ask, made)`, the answers of the derivative rules of mcrisk
(mcrisk/rules_paths.mojo, 21760), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `random`, the one that holds the table mojolearn.mcrisk.functions.v1 (mcrisk/function_rows_mcrisk.mojo);
the single library calls it from autograd/rule_rows.mojo.

A SETTING GIVEN AS A TENSOR ({"@value": i}: the S, r or sigma of a simulated price) is an array of the rule's own under the
setting's name (lane w1106g; RULE_T_VALUES): its statement asks for the array first (`RuleStatement.arg`) and for the number only
where none was given, so nothing of one call's number stays in a binding.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_parts import PATHS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from mcrisk.rules_paths import paths_find, paths_state, paths_words


struct PathRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return paths_find(name) if name.startswith("mcrisk.") else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == PATHS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return paths_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return paths_state(call, s)


def rule_rows_mcrisk(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the paths' and prices' rules to one question of the rule door (module note)."""
    return rule_rows_of[PathRules](operation, ask, made)
