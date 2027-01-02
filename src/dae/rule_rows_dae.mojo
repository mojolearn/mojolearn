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
from autograd.rule_door import RULE_T_WIDE  # lane w1463 (lane w1467's hookup)


struct DaeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return dae_rule_find(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1463 (lane w1467's for_the_fable_lane.txt A1): both rules serve a FLOAT64 call: dae.solve_dae_vjp and
        # dae.consistent_initial_conditions_vjp take dtype
        return RULE_T_WIDE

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
