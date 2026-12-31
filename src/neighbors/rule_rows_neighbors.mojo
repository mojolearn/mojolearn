# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE NEAREST ROWS' CLASSES (lane w1249; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_neighbors(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form |
the fitted attribute | the parameters | the statement's word). The statements are neighbors/rules_neighbors.mojo's.

WHICH UNIT COMPILES IT: `neighbors`, which holds the member families NEIGHBORS and XNEIGHBORS; KDTree and BallTree, members of the unit
cluster, are asked here too (capi/split/front/autograd/rule_rows.mojo `_beside`), for their distances are these. The single library calls
it from autograd/rule_rows.mojo. PageRank's scores (neighbors/rules_ranks_of_nodes.mojo) are asked here too, whichever unit holds the
graphs' family.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade, RULE_FIT_X
from neighbors.rules_neighbors import neighbors_reads, neighbors_state
from neighbors.rules_ranks_of_nodes import nodes_ranked

comptime NEIGHBOR_LINES: StaticString = """
NearestNeighbors.kneighbors,KNeighborsTransformer.kneighbors,KNeighborsClassifier.kneighbors,KNeighborsRegressor.kneighbors|stated||metric,p,metric_params,#_fit_X|near
NearestNeighbors.radius_neighbors,KNeighborsClassifier.radius_neighbors,KNeighborsRegressor.radius_neighbors,RadiusNeighborsTransformer.radius_neighbors,RadiusNeighborsClassifier.radius_neighbors,RadiusNeighborsRegressor.radius_neighbors|stated||metric,p,metric_params,#_fit_X|edges
NearestNeighbors.kneighbors_graph,NearestNeighbors.radius_neighbors_graph,KNeighborsTransformer.transform,KNeighborsTransformer.kneighbors_graph,RadiusNeighborsTransformer.transform,RadiusNeighborsTransformer.radius_neighbors_graph|stated||metric,p,metric_params,#_fit_X|graph
KNeighborsClassifier.kneighbors_graph,KNeighborsClassifier.radius_neighbors_graph,RadiusNeighborsClassifier.radius_neighbors_graph|stated||metric,p,metric_params,#_fit_X|graph
KNeighborsRegressor.kneighbors_graph,KNeighborsRegressor.radius_neighbors_graph,RadiusNeighborsRegressor.radius_neighbors_graph|stated||metric,p,metric_params,#_fit_X|graph
KDTree.query,BallTree.query|stated||metric,p,metric_params,#data|near
KDTree.query_radius,BallTree.query_radius|stated||metric,p,metric_params,#data|edges
KNeighborsRegressor.predict,KNeighborsClassifier.predict_proba|stated||metric,p,metric_params,weights,n_neighbors,#_fit_X|votes
RadiusNeighborsRegressor.predict,RadiusNeighborsClassifier.predict_proba|stated||metric,p,metric_params,weights,radius,#_fit_X|ball
LocalOutlierFactor.score_samples|stated||metric,p,metric_params,n_neighbors,#_fit_X|outlier
LocalOutlierFactor.decision_function|stated||metric,p,metric_params,n_neighbors,contamination,#_fit_X|outlier
LocalOutlierFactor.negative_outlier_factor_|fitted||metric,p,metric_params,n_neighbors,#_fit_X|outlier
NearestCentroid.decision_function,NearestCentroid.predict_proba,NearestCentroid.predict_log_proba|stated||metric,shrink_threshold,#class_prior_|centroids
PageRank.pagerank_|fitted||alpha,personalization,weight|ranked
"""


struct NeighborRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 21 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return NEIGHBOR_LINES

    @staticmethod
    def through() -> String:
        return String("these same methods', in the fitted rows (and a regressor's y), fitted by fit(X) or fit(X, y): which rows are ") + (
            "nearest is the search's choice, held constant. Not with metric_params, mode='connectivity' or a shrunken centroid. "
            "And PageRank.pagerank_ in the weights A, every node with an outgoing edge")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def output_of(word: String) -> Int:
        # (a ragged list answers the offsets, the rows' numbers, the distances; a sparse graph its data first, then indices and indptr:
        # tools/ops/gen_member_schema.py `sparse_answers_in_order`)
        return 2 if word == "edges" else 0

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "ranked":
            return call.whole("@fit", 0) == RULE_FIT_X
        return neighbors_reads(call, word, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return nodes_ranked(call, s) if word == "ranked" else neighbors_state(call, s, word)


def rule_rows_neighbors(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the nearest rows' classes to one question of the rule door (module note)."""
    return member_rows_of[NeighborRules](operation, ask, made)
