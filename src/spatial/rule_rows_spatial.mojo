# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF SPATIAL'S POINTS AND DISTANCES (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/
rule_door.mojo THE RULE INTERFACE): `rule_rows_spatial(operation, ask, made)`, as autograd/rule_family.mojo asks a family.

  spatial/rules_arc.mojo         geometric_slerp (8968)
  spatial/rules_distances.mojo   spatial's distances, and the pairwise distances and kernels of metrics (8890 .. 8899)
  spatial/rules_points.mojo      procrustes, directed_hausdorff, the hyperrectangles, the weights of the distances that count (21103)
  spatial/rules_hulls.mojo       ConvexHull and HalfspaceIntersection (23400), Voronoi, SphericalVoronoi and the k-d tree's distances
                                 (23401), whose tables are the graph functions' (unit graphfn): asked of this unit all the same

WHICH UNIT COMPILES IT: `stats`, the one that holds the tables mojolearn.spatial.distance.v1 and mojolearn.spatial.points.v1
(spatial/function_rows_distance.mojo); the single library calls it from autograd/rule_rows.mojo. THREE NAMES HAVE ANOTHER TABLE:
spatial.procrustes is linalg's (unit linalgfn), and its rule is asked of this unit beside spatial's others; metrics.dist_to_rdist and metrics.rdist_to_dist are utils' (unit prepfn), and their rule, which reads a metric's name as every
distance's does (`_distance`), is asked of this unit all the same: capi/split/front/autograd/rule_rows.mojo `_beside`.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.function_node_words import FN_EXTENT_DET, FN_EXTENT_NONE
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_EXTENT, rule_record_names, rule_record_outs
from autograd.rule_family import RuleFamily, rule_rows_of
from spatial.rules_arc import FN_RULE_ARC, fn_arc_rule
from spatial.rules_distances import (
    FN_RULE_DISTANCES_FIRST, FN_RULE_DISTANCES_LAST, fn_distances_find, fn_distances_rule, fn_distances_words,
)
from spatial.rules_hulls import (
    DIAGRAM_RULE, HULL_RULE, diagram_outputs, diagram_state, hull_extent, hull_rule, hulls_find, hulls_words,
)
from spatial.rules_points import POINTS_FIRST, points_find, points_state, points_words


struct SpatialRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "spatial.geometric_slerp":
            return FN_RULE_ARC
        var rule = points_find(name)
        if rule < 0:
            rule = hulls_find(name)  # lane w1248
        return rule if rule >= 0 else fn_distances_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule == FN_RULE_ARC or rule == POINTS_FIRST or rule == HULL_RULE or rule == DIAGRAM_RULE
                or (rule >= FN_RULE_DISTANCES_FIRST and rule <= FN_RULE_DISTANCES_LAST))

    @staticmethod
    def words(name: String) raises -> String:
        if name == "spatial.geometric_slerp":
            return String(". Its rule serves start, end and t")
        return fn_distances_words(name) + points_words(name) + hulls_words(name)

    @staticmethod
    def first_alone(name: String) raises -> Bool:
        # lane w1439 (audit w1430, T8): the arc's rule is the derivative for start and end ON THE SPHERE (spatial/
        # rules_arc.mojo); its own derivative is not the function's second derivative across the sphere
        return name == "spatial.geometric_slerp"

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        # (a hull's facets, counted by the call's own record: RULE_OP_EXTENT below, as a determinant's form is)
        return FN_EXTENT_DET if rule == HULL_RULE else FN_EXTENT_NONE

    @staticmethod
    def inlines(rule: Int) -> Bool:
        # (the arc, and the tables of distances: optimal transport's cost between points is cdist's own answer, ot/rules_ot.mojo)
        return rule == FN_RULE_ARC or rule == FN_RULE_DISTANCES_FIRST

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == FN_RULE_ARC:
            return rule_reads_all(call) and fn_arc_rule(call, r)
        if rule == HULL_RULE:
            return rule_reads_all(call) and hull_rule(call, r, extent)
        return fn_distances_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == POINTS_FIRST or rule == DIAGRAM_RULE

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == DIAGRAM_RULE:
            diagram_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return diagram_state(call, s) if rule == DIAGRAM_RULE else points_state(call, s)


def rule_rows_spatial(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the points' and distances' rules to one question of the rule door (module note)."""
    if operation == RULE_OP_EXTENT:
        if ask.rule != HULL_RULE:
            return False
        made.number = hull_extent(rule_record_names(ask)[], rule_record_outs(ask)[])
        return True
    return rule_rows_of[SpatialRules](operation, ask, made)
