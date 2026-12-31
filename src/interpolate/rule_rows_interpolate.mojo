# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF interpolate (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_interpolate(operation, ask, made)`, the answers of the derivative rules of interpolate, as
autograd/rule_family.mojo asks a family for them.

  interpolate/rules_curves.mojo   its fits and its calculus, by their own formulas (20800)
  interpolate/rules_fits.mojo     the parametric and the scattered fits, a spline's roots, a simplex's weights and the transposed
                                  evaluations (23300, 23301)
  interpolate/rules_maps.mojo     its evaluations, linear in one argument, and the calculus of pieces and splines (8981 .. 8988)

WHICH UNIT COMPILES IT: `interpolate`, the one that holds the table mojolearn.interpolate.functions.v1
(interpolate/function_rows_interpolate.mojo); the single library calls it from autograd/rule_rows.mojo. ONE NAME HAS ANOTHER
TABLE: interpolate.ppoly is answered by the unit `integrate` (mojolearn.integrate.functions.v1), and its rule, which is bpoly's
and bspline's (`_evaluate`), is asked of this unit all the same: capi/split/front/autograd/rule_rows.mojo `_beside` says so.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from interpolate.rules_curves import CURVES_FIRST, fn_curves_find, fn_curves_outputs, fn_curves_state, fn_curves_words
from interpolate.rules_fits import (
    FITS_BACKWARD, FITS_FORMULA, fits_backward_rule, fits_find, fits_outputs, fits_state, fits_words,
)
from interpolate.rules_maps import FN_RULE_MAPS_FIRST, FN_RULE_MAPS_LAST, fn_maps_find, fn_maps_rule, fn_maps_words


struct InterpolateRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("interpolate."):
            return -1
        var rule = fn_curves_find(name)
        if rule < 0:
            rule = fits_find(name)  # (lane w1248)
        return rule if rule >= 0 else fn_maps_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == CURVES_FIRST or rule == FITS_FORMULA or rule == FITS_BACKWARD
                or (rule >= FN_RULE_MAPS_FIRST and rule <= FN_RULE_MAPS_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        if fits_find(name) >= 0:
            return fits_words(name)
        return fn_curves_words(name) + fn_maps_words(name)  # (each name has words in one of the two only)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule != CURVES_FIRST and rule != FITS_FORMULA

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == FITS_BACKWARD:
            return fits_backward_rule(call, r)
        return fn_maps_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == CURVES_FIRST or rule == FITS_FORMULA

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == FITS_FORMULA:
            fits_outputs(call, outputs, dims)
        else:
            fn_curves_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return fits_state(call, s) if rule == FITS_FORMULA else fn_curves_state(call, s)


def rule_rows_interpolate(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of interpolate's rules to one question of the rule door (module note)."""
    return rule_rows_of[InterpolateRules](operation, ask, made)
