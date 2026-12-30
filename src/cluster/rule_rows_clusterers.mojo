# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CENTROID FITS' CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_clusterers(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link). Every form here is one that every family has: lines alone.

WHICH UNIT COMPILES IT: `cluster`, which holds the member families KMEANS, XCLUSTER and CLUSTER_EXT; the mixtures' densities are asked
of the unit prob (naive_bayes/rule_rows_densities.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade

comptime CLUSTERER_LINES: StaticString = """
KMeans.transform,MiniBatchKMeans.transform,BisectingKMeans.transform|centres|cluster_centers_||
KMeans.score,MiniBatchKMeans.score,BisectingKMeans.score|score|transform|n_clusters|nearest
NeighborhoodComponentsAnalysis.transform|project|components_||
"""


struct ClustererRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 4 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return CLUSTERER_LINES


def rule_rows_clusterers(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the centroid fits' classes to one question of the rule door (module note)."""
    return member_rows_of[ClustererRules](operation, ask, made)
