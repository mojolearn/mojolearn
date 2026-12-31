# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE INDEXES, THE IMPUTER BY NEAREST ROWS AND THE GROUPS OF A GRAPH (lane w1250; AGENTS.md "Where a body lives";
autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_searches(operation, ask, made)`, as autograd/member_family.mojo asks a family of
classes (A LINE: the methods | the form | the fitted attribute | the parameters | the statement's word). The statements:

  found    x_ann/rules_indexes.mojo           the distances an index answers
  filled   neighbors/rules_imputer.mojo       KNNImputer.transform and fit_transform
  quality  x_neighbors/rules_communities.mojo Louvain.modularity_, Leiden.quality_ through the fit's adjacency

WHICH UNIT COMPILES IT: `neighbors`, which holds the member families NEIGHBORS, XNEIGHBORS and GRAPH. The single library calls it from
autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from neighbors.rules_imputer import imputer_reads, imputer_state
from x_ann.rules_indexes import indexes_reads, indexes_state
from x_neighbors.rules_communities import communities_reads, communities_state

comptime SEARCH_LINES: StaticString = """
CagraIndex.search|stated||#dataset_|found
IVFIndex.search|stated||metric,#list_indices_,#centers_|found
IVFSQIndex.search|stated||#list_indices_,#centers_|found
IVFPQIndex.search|stated||pq_dim,pq_bits,#list_indices_,#centers_|found
IVFRaBitQIndex.search|stated||#list_indices_,#centers_,#whole seed_|found
KNNImputer.transform|stated||missing_values,n_neighbors,weights,add_indicator,#_fit_X,#_missing_features|filled
KNNImputer.fit_transform|stated||missing_values,n_neighbors,weights,add_indicator|filled
Louvain.modularity_|fitted||resolution,#whole n_communities_|quality
Leiden.quality_|fitted||resolution,objective_function,directed,use_weights,#whole n_communities_|quality
"""


struct SearchRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 30 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return SEARCH_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name == "Louvain.modularity_" or name == "Leiden.quality_":
            return String(". Its rule serves A, the dense adjacency of the fit, with the groups standing; with use_weights=False every edge ") + (
                "weighs 1 and nothing moves")
        if name.startswith("KNNImputer."):
            return String(". Its rule serves X, and the fitted rows of transform; which rows are nearest is held constant")
        if name.startswith("CagraIndex.") or name.startswith("IVFIndex."):
            return String(". Its rule serves queries, and the rows of the fit, for the distances of search; which rows are found is held ") + (
                "constant")
        if name.startswith("IVF"):
            return String(". Its rule serves queries, for the distances of search to the codes found; the codes of the rows are decisions")
        return String("")

    @staticmethod
    def through() -> String:
        return String("an index's distances and an imputer's cells in the fitted rows, a partition's quality in the graph")

    @staticmethod
    def reads_any_fit(word: String) -> Bool:
        return True

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "found":
            return indexes_reads(call, names, dims)
        return imputer_reads(call, names, dims) if word == "filled" else communities_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        if word == "found":
            return indexes_state(call, s)
        return imputer_state(call, s) if word == "filled" else communities_state(call, s)


def rule_rows_searches(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of these classes to one question of the rule door (module note)."""
    return member_rows_of[SearchRules](operation, ask, made)
