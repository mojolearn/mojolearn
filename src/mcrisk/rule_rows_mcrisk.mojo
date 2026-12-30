# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE SIMULATED PATHS AND PRICES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_mcrisk(operation, ask, made)`, the answers of the derivative rules of mcrisk
(mcrisk/rules_paths.mojo, 21760; the worst scenarios and the stress test: mcrisk/rules_tails.mojo, 21105; an option's price, its Greeks
and its implied volatility: mcrisk/rules_options.mojo, 8961), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `random`, the one that holds the table mojolearn.mcrisk.functions.v1 (mcrisk/function_rows_mcrisk.mojo);
the single library calls it from autograd/rule_rows.mojo.

A SETTING GIVEN AS A TENSOR ({"@value": i}: the S, r or sigma of a simulated price) is an array of the rule's own under the
setting's name (lane w1106g; RULE_T_VALUES): its statement asks for the array first (`RuleStatement.arg`) and for the number only
where none was given, so nothing of one call's number stays in a binding.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_parts import PATHS_FIRST
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES
from autograd.rule_family import RuleFamily, rule_rows_of
from mcrisk.rules_options import OPTIONS_RULE, options_find, options_rule, options_words
from mcrisk.rules_paths import paths_find, paths_state, paths_words
from mcrisk.rules_tails import TAILS_FIRST, tails_find, tails_state, tails_words


struct PathRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("mcrisk."):
            return -1
        var rule = tails_find(name)
        if rule < 0:
            rule = options_find(name)
        return rule if rule >= 0 else paths_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == PATHS_FIRST or rule == TAILS_FIRST or rule == OPTIONS_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return paths_words(name) + tails_words(name) + options_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return options_rule(call, r)

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_VALUES if rule == PATHS_FIRST else 0

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule != OPTIONS_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a tail has no rule then; a path's refusal names the setting)
        return stated_reads_all(call, rule == TAILS_FIRST)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return tails_state(call, s) if rule == TAILS_FIRST else paths_state(call, s)


def rule_rows_mcrisk(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the paths' and prices' rules to one question of the rule door (module note)."""
    return rule_rows_of[PathRules](operation, ask, made)
