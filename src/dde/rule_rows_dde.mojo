# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE DELAY EQUATIONS (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_dde(operation, ask, made)`, the
answers of the derivative rule of dde.solve_dde (dde/rules_dde.mojo) as autograd/rule_family.mojo asks a family for them. The unit
`dde` compiles it, beside the table mojolearn.dde.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_door import RULE_T_WIDE  # lane w1463 (lane w1464's hookup: dde.solve_dde_vjp takes dtype)
from autograd.rule_family import RuleFamily, rule_rows_of
from dde.rules_dde import DDE_RULE, dde_rule, dde_rule_find, dde_rule_words


struct DdeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return dde_rule_find(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1463 (lane w1464's for_the_fable_lane.txt 1): the rule serves a FLOAT64 call: its one call of
        # dde.solve_dde_vjp computes by the word dtype names, and the kit writes the rule's steps in float64
        return RULE_T_WIDE

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == DDE_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return dde_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return dde_rule(call, r, arguments)


def rule_rows_dde(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the delay equations' rules to one question of the rule door (module note)."""
    return rule_rows_of[DdeRules](operation, ask, made)
