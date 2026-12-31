# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CONTROLLED EQUATIONS (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_cde(operation, ask, made)`, the
answers of the derivative rules of mojolearn.cde (cde/rules_cde.mojo) as autograd/rule_family.mojo asks a family for them. The unit `cde`
compiles it, beside the table mojolearn.cde.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from cde.rules_cde import cde_rule, cde_rule_find, cde_rule_holds, cde_rule_words


struct CdeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return cde_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return cde_rule_holds(rule)

    @staticmethod
    def words(name: String) raises -> String:
        return cde_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return cde_rule(rule, call, r, arguments)


def rule_rows_cde(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the controlled equations' rules to one question of the rule door (module note)."""
    return rule_rows_of[CdeRules](operation, ask, made)
