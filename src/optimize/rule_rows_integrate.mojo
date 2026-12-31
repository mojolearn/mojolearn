# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE QUADRATURES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_integrate(operation, ask, made)`, the answers of the derivative rules of the table
mojolearn.integrate.functions.v1, as autograd/rule_family.mojo asks a family for them (lane w1248).

  optimize/rules_quadrature.mojo   the integrals of a user's program, nsum, interpolate.approximate_taylor_polynomial (23200)
  optimize/rules_bvp.mojo          solve_bvp, by the implicit function theorem on its collocation equations (23201)
  optimize/rules_density.mojo      the methods of stats.rv_continuous, a distribution given by its density (23202)
  optimize/rules_program_windows.mojo   ndimage's functions of a user's program, whose table is the unit image's and whose programs this
                                   unit evaluates (23500, 23501): asked of it by capi/split/front/autograd/rule_rows.mojo `_beside`
  optimize/rules_resampled_program.mojo   stats.bootstrap, stats.permutation_test and stats.monte_carlo_test, whose tables are the units
                                   meta's and statfn's and whose statistic may be such a program (21116; lane w1287): asked of it likewise

The initial value problems are optimize/rule_rows_ivp.mojo's, the integrals of samples signal/rule_rows_integrals.mojo's, and the rule of
interpolate.ppoly, which this table answers too, interpolate/rule_rows_interpolate.mojo's.

WHICH UNIT COMPILES IT: `integrate`; the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; EXTENT once per boundary value problem that carries a gradient. State: none. Unsafe
memory operations: none."""
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_EXTENT, RULE_T_VALUES, rule_record_names, rule_record_outs
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rules_bvp import BVP_RULE, bvp_extent, bvp_rule, bvp_words
from optimize.rules_density import DENSITY_RULE, density_find, density_state, density_words
from optimize.rules_program_windows import (
    CALLABLES_FILTER, CALLABLES_FORMULA, callables_find, callables_rule, callables_state, callables_words,
)
from optimize.rules_quadrature import QUADRATURE_RULE, quadrature_find, quadrature_rule, quadrature_words
from optimize.rules_resampled_program import resampled_state, resampled_words
from resample.rules_resampled import RESAMPLED_RULE, fn_resampled_find


struct IntegrateRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name.startswith("ndimage."):
            return callables_find(name)
        if name.startswith("stats."):
            var resampled = fn_resampled_find(name)  # lane w1287
            return resampled if resampled >= 0 else density_find(name)  # lane w1268
        return BVP_RULE if name == "integrate.solve_bvp" else quadrature_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == QUADRATURE_RULE or rule == BVP_RULE or rule == DENSITY_RULE or rule == CALLABLES_FILTER
                or rule == CALLABLES_FORMULA or rule == RESAMPLED_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("ndimage."):
            return callables_words(name)
        if name.startswith("stats."):
            return resampled_words(name) if fn_resampled_find(name) >= 0 else density_words(name)
        return bvp_words() if name == "integrate.solve_bvp" else quadrature_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # (a limit that is a number of the function may be a tensor)
        return RULE_T_VALUES if rule == QUADRATURE_RULE else 0

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        # (the nodes of the last mesh, counted by the call's own record: RULE_OP_EXTENT below, as a determinant's form is)
        return FN_EXTENT_DET if rule == BVP_RULE else FN_EXTENT_NONE

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == CALLABLES_FILTER:
            return callables_rule(call, r)
        return bvp_rule(call, r, extent) if rule == BVP_RULE else quadrature_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == CALLABLES_FORMULA or rule == DENSITY_RULE or rule == RESAMPLED_RULE

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == RESAMPLED_RULE:
            return resampled_state(call, s)
        return density_state(call, s) if rule == DENSITY_RULE else callables_state(call, s)


def rule_rows_integrate(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the quadratures' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_EXTENT:
        if ask.rule != BVP_RULE:
            return False
        made.number = bvp_extent(rule_record_names(ask)[], rule_record_outs(ask)[])
        return True
    return rule_rows_of[IntegrateRules](operation, ask, made)
