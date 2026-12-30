# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF SPATIAL'S POINTS (lane w1110b, 2026-12-30; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_spatial(operation, ask, made)`, the answers of the derivative rules of spatial's functions of points
(spatial/rules_arc.mojo), as autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `stats`, the one that holds the tables mojolearn.spatial.distance.v1 and mojolearn.spatial.points.v1
(spatial/function_rows_distance.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from spatial.rules_arc import FN_RULE_ARC, fn_arc_rule


struct SpatialRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return FN_RULE_ARC if name == "spatial.geometric_slerp" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == FN_RULE_ARC

    @staticmethod
    def words(name: String) raises -> String:
        if name == "spatial.geometric_slerp":
            return String(". Its rule serves start, end and t")
        if name == "spatial.SphericalVoronoi":
            return String(". Its regions are lists of vertices that jump as the points move")
        return String("")

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return rule_reads_all(call) and fn_arc_rule(call, r)


def rule_rows_spatial(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the points' rules to one question of the rule door (module note)."""
    return rule_rows_of[SpatialRules](operation, ask, made)
