# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF astro (lane w1110c; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_astro(operation, ask, made)`, the answers of the derivative rules of astro's quaternions and frames
(astro/rules_astro.mojo, 8973 and 8974) and of its orbits and direct geodesic (astro/rules_orbits.mojo, 21793), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the table mojolearn.astro.functions.v1 (astro/function_rows_astro.mojo);
the single library calls it from autograd/rule_rows.mojo. (spatial.transform's rotations are another table's:
astro/rule_rows_rotations.mojo, unit rotations.)

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from astro.rules_astro import FN_RULE_ATTITUDE, FN_RULE_FRAME, fn_astro_find, fn_astro_rule, fn_astro_words
from astro.rules_orbits import ORBITS_RULE, orbits_find, orbits_outputs, orbits_state, orbits_words


struct AstroRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_astro_find(name)
        return rule if rule >= 0 else orbits_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_ATTITUDE or rule == FN_RULE_FRAME or rule == ORBITS_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return fn_astro_words(name) + orbits_words(name)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule != ORBITS_RULE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_astro_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == ORBITS_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        orbits_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return orbits_state(call, s)


def rule_rows_astro(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of astro's rules to one question of the rule door (module note)."""
    return rule_rows_of[AstroRules](operation, ask, made)
