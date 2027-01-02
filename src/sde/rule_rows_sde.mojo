# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE STOCHASTIC SOLVERS (autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_sde(operation, ask, made)`, the
answers of the derivative rules of sde.sdeint and kinetics.simulate_network (sde/rules_sde.mojo) as autograd/rule_family.mojo asks a family for
them. The unit `sde` compiles it, beside the tables mojolearn.sde.functions.v1 and mojolearn.kinetics.functions.v1; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from sde.rules_sde import NETWORK_RULE, SDE_RULE, network_rule, sde_rule, sde_rule_find, sde_rule_words
from autograd.rule_door import RULE_T_WIDE  # lane w1463 (lane w1464's hookup)


struct SdeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return sde_rule_find(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1463 (lane w1464's for_the_fable_lane.txt 3): sde.sdeint's rule serves a FLOAT64 call (sde.sdeint_vjp
        # takes dtype); the network's has no gradient in either width
        return RULE_T_WIDE if rule == SDE_RULE else 0

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == SDE_RULE or rule == NETWORK_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return sde_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == NETWORK_RULE:
            return network_rule(call, r)
        return sde_rule(call, r, arguments)


def rule_rows_sde(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the stochastic solvers' rules to one question of the rule door (module note)."""
    return rule_rows_of[SdeRules](operation, ask, made)
