# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF PDE (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_pde(operation, ask, made)`, the answers of the derivative rules of pde's solvers
(pde/rules_linear_steps.mojo, the linear ones by their own transpose; pde/rules_field_steps.mojo, the others by their steps
written again), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the table mojolearn.pde.functions.v1 (astro/function_rows_astro.mojo);
the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade, RULE_T_VALUES, RULE_T_WIDE
from autograd.rule_family import RuleFamily, rule_rows_of
from pde.rules_field_steps import PDE_FIELDS_FIRST, pde_fields_find, pde_fields_state, pde_fields_words
from pde.rules_linear_steps import FN_RULE_STEPS, fn_steps_find, fn_steps_rule, fn_steps_words


struct PdeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = fn_steps_find(name)
        return rule if rule >= 0 else pde_fields_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_STEPS or rule == PDE_FIELDS_FIRST

    @staticmethod
    def words(name: String) raises -> String:
        return fn_steps_words(name) + pde_fields_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # a coefficient given as a tensor (a diffusivity, a speed, a velocity, a viscosity, grav, bc_value) is an array of the
        # rule's own under its name (lane w1187). The linear solvers' rule serves a float64 call (lane w1465), and so do the
        # statements of shallow_water and spectral_burgers (lane w1478: pde/rules_field_steps.mojo IN FLOAT64)
        return RULE_T_VALUES | RULE_T_WIDE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_steps_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == PDE_FIELDS_FIRST

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return pde_fields_state(call, s)


def rule_rows_pde(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of pde's rules to one question of the rule door (module note)."""
    return rule_rows_of[PdeRules](operation, ask, made)
