# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE CENTROID FITS' CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_clusterers(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods |
the form | the fitted attribute | the parameters | the link). The forms are those every family has, but for a mean shift's centres and
OPTICS' distances through the fit (cluster/rules_groups.mojo, the functions' own statements) and Harmony's corrected cells
(x_cluster/rules_harmony.mojo, its passes one by one).

WHICH UNIT COMPILES IT: `cluster`, which holds the member families KMEANS, XCLUSTER and CLUSTER_EXT; the mixtures' densities are asked
of the unit prob (naive_bayes/rule_rows_densities.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_FIT_ROWS, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from cluster.rules_groups import dense_state, shifted_state
from x_cluster.rules_harmony import harmonized_state

comptime CLUSTERER_LINES: StaticString = """
KMeans.transform,MiniBatchKMeans.transform,BisectingKMeans.transform|centres|cluster_centers_||
KMeans.score,MiniBatchKMeans.score,BisectingKMeans.score|score|transform|n_clusters|nearest
NeighborhoodComponentsAnalysis.transform|project|components_||
MeanShift.cluster_centers_|fitted||bandwidth|shifted
OPTICS.core_distances_|fitted||min_samples,metric,p,metric_params|dense
OPTICS.reachability_|fitted||min_samples,metric,p,metric_params|reached
Harmony.embedding_,Harmony.R_,Harmony.cluster_centers_|fitted||theta,sigma,lamb,alpha,tau,block_size,max_iter_kmeans,reference_values,random_state,#whole n_clusters_,#whole n_iter_|harmonized
"""


struct ClustererRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 4 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return CLUSTERER_LINES

    @staticmethod
    def through() -> String:
        return String("MeanShift.cluster_centers_, OPTICS.core_distances_ and OPTICS.reachability_, fitted by fit(X), with the clusters ") + (
            "and the order standing, and Harmony's embedding_, R_ and cluster_centers_, fitted by fit(X, batch) with one batch covariate, a "
            "tensor of whole numbers, and at most five clustering iterations a round: fit any other on detached tensors")

    @staticmethod
    def reads_fit(word: String) -> Bool:
        return word != "harmonized"  # (the three statements of the rows of the fit alone)

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return word == "harmonized"  # (the rows and their batches)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "reached":
            names.append(String("#predecessor_"))
            dims.append([call.out_shape.count()])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "harmonized":
            return harmonized_state(call, s)
        var x = s.arg(String(MEMBER_FIT_ROWS))
        if x < 0 or s.p.rank(x) != 2:
            return -1
        if word == "shifted":
            return shifted_state(call, s, x)
        return dense_state(call, s, x, s.others[0] if word == "reached" else -1, word == "reached")


def rule_rows_clusterers(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the centroid fits' classes to one question of the rule door (module note)."""
    return member_rows_of[ClustererRules](operation, ask, made)
