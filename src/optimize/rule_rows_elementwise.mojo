# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RULE ROWS OF scipy.optimize.elementwise (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_elementwise(operation, ask,
made)`, the answers of the derivative rules of find_root and find_minimum (optimize/rules_elementwise.mojo) as
autograd/rule_family.mojo asks a family for them. The unit `elementwise` compiles it, beside the table
mojolearn.optimize.elementwise.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rules_elementwise import EW_MINIMUM_RULE, EW_ROOT_RULE, elementwise_rule, elementwise_rule_find, elementwise_rule_words


struct ElementwiseRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return elementwise_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == EW_ROOT_RULE or rule == EW_MINIMUM_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return elementwise_rule_words(name)

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """A root and a minimum do not depend on the bracket they were looked for in."""
        return [String("init")]

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return elementwise_rule(rule, call, r, arguments)


def rule_rows_elementwise(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the elementwise searches' rules to one question of the rule door (module note)."""
    return rule_rows_of[ElementwiseRules](operation, ask, made)
