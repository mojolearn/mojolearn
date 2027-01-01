# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF mojolearn.recsys (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_recsys(operation, ask, made)`, the answers of its
derivative rules (recsys/rules_recsys.mojo) as autograd/rule_family.mojo asks a family for them. The unit `recsys` compiles it, beside the
table mojolearn.recsys.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from recsys.rules_recsys import recsys_rule, recsys_rule_find, recsys_rule_holds, recsys_rule_words


struct RecsysRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return recsys_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return recsys_rule_holds(rule)

    @staticmethod
    def words(name: String) raises -> String:
        return recsys_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return recsys_rule(rule, call, r, arguments)


def rule_rows_recsys(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the recommenders' rules to one question of the rule door (module note)."""
    return rule_rows_of[RecsysRules](operation, ask, made)
