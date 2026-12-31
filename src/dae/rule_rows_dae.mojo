# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DIFFERENTIAL-ALGEBRAIC SOLVER (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_dae(operation, ask,
made)`, the answers of the derivative rules of dae's functions (dae/rules_dae.mojo) as autograd/rule_family.mojo asks a family for
them. The unit `dae` compiles it, beside the table mojolearn.dae.functions.v1; the single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from dae.rules_dae import DAE_RULE, DAE_START_RULE, dae_rule, dae_rule_find, dae_rule_words


struct DaeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return dae_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == DAE_RULE or rule == DAE_START_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return dae_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return dae_rule(rule, call, r, arguments)


def rule_rows_dae(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the differential-algebraic solver's rules to one question of the rule door (module note)."""
    return rule_rows_of[DaeRules](operation, ask, made)
