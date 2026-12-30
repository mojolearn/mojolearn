# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF interpolate (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_interpolate(operation, ask, made)`, the answers of the derivative rules of interpolate's fits and of its
calculus (interpolate/rules_curves.mojo, 20800), as autograd/rule_family.mojo asks a family for them. The evaluations, which are
maps, are still the `rules` unit's (autograd/function_rules_maps.mojo).

WHICH UNIT COMPILES IT: `interpolate`, the one that holds the table mojolearn.interpolate.functions.v1
(interpolate/function_rows_interpolate.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from interpolate.rules_curves import CURVES_FIRST, fn_curves_find, fn_curves_outputs, fn_curves_state, fn_curves_words


struct InterpolateRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return fn_curves_find(name) if name.startswith("interpolate.") else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == CURVES_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return fn_curves_words(name)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        fn_curves_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fn_curves_state(call, s)


def rule_rows_interpolate(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of interpolate's rules to one question of the rule door (module note)."""
    return rule_rows_of[InterpolateRules](operation, ask, made)
