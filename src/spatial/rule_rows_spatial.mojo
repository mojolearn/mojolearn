# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF SPATIAL'S POINTS AND DISTANCES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_spatial(operation, ask, made)`, as autograd/rule_family.mojo asks a family.

  spatial/rules_arc.mojo         geometric_slerp (8968)
  spatial/rules_distances.mojo   spatial's distances, and the pairwise distances and kernels of metrics (8890 .. 8899)
  spatial/rules_points.mojo      procrustes, directed_hausdorff, the hyperrectangles (21103)

WHICH UNIT COMPILES IT: `stats`, the one that holds the tables mojolearn.spatial.distance.v1 and mojolearn.spatial.points.v1
(spatial/function_rows_distance.mojo); the single library calls it from autograd/rule_rows.mojo. THREE NAMES HAVE ANOTHER TABLE:
spatial.procrustes is linalg's (unit linalgfn), and its rule is asked of this unit beside spatial's others; metrics.dist_to_rdist and metrics.rdist_to_dist are utils' (unit prepfn), and their rule, which reads a metric's name as every
distance's does (`_distance`), is asked of this unit all the same: capi/split/front/autograd/rule_rows.mojo `_beside`.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from spatial.rules_arc import FN_RULE_ARC, fn_arc_rule
from spatial.rules_distances import (
    FN_RULE_DISTANCES_FIRST, FN_RULE_DISTANCES_LAST, fn_distances_find, fn_distances_rule, fn_distances_words,
)
from spatial.rules_points import POINTS_FIRST, points_find, points_state, points_words


struct SpatialRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "spatial.geometric_slerp":
            return FN_RULE_ARC
        var rule = points_find(name)
        return rule if rule >= 0 else fn_distances_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_ARC or rule == POINTS_FIRST or (rule >= FN_RULE_DISTANCES_FIRST and rule <= FN_RULE_DISTANCES_LAST)

    @staticmethod
    def words(name: String) raises -> String:
        if name == "spatial.geometric_slerp":
            return String(". Its rule serves start, end and t")
        if name == "spatial.SphericalVoronoi":
            return String(". Its regions are lists of vertices that jump as the points move")
        return fn_distances_words(name) + points_words(name)

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule == FN_RULE_ARC

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == FN_RULE_ARC:
            return rule_reads_all(call) and fn_arc_rule(call, r)
        return fn_distances_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == POINTS_FIRST

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return points_state(call, s)


def rule_rows_spatial(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the points' and distances' rules to one question of the rule door (module note)."""
    return rule_rows_of[SpatialRules](operation, ask, made)
