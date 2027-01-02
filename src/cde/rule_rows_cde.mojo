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
from autograd.rule_door import RULE_T_WIDE  # lane w1463 (lane w1464's hookup)
from cde.rules_cde import CDE_RULE_LOGSIG


struct CdeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return cde_rule_find(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1463 (lane w1464's for_the_fable_lane.txt 2, corrected by its audit): the rules whose transpose takes
        # dtype serve a FLOAT64 call: the coefficients' four, the path's evaluation, cdeint, logsig_windows (22720 to
        # 22726); the neural form's and the fit's functions have no dtype
        return RULE_T_WIDE if rule <= CDE_RULE_LOGSIG else 0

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
