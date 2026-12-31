# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE NUMERICAL DERIVATIVES (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_differentiate(operation, ask, made)`, the
answers of the derivative rules of differentiate.derivative, jacobian and hessian (differentiate/rules_differentiate.mojo) as
autograd/rule_family.mojo asks a family for them. The unit `differentiate` compiles it, beside the table
mojolearn.differentiate.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from differentiate.rules_differentiate import (
    differentiate_rule, differentiate_rule_find, differentiate_rule_holds, differentiate_rule_words,
)


struct DifferentiateRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return differentiate_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return differentiate_rule_holds(rule)

    @staticmethod
    def words(name: String) raises -> String:
        return differentiate_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return differentiate_rule(rule, call, r, arguments)


def rule_rows_differentiate(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the numerical derivatives' rules to one question of the rule door (module note)."""
    return rule_rows_of[DifferentiateRules](operation, ask, made)
