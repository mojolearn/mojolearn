# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE MERGING CLASSES (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_merges(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the form | the
fitted attribute | the parameters | the link): Birch and FeatureAgglomeration, by forms that every family has, and, through the fit, the
heights of AgglomerativeClustering's merges and HDBSCAN's core distances (hierarchy/rules_merges_of_rows.mojo).

WHICH UNIT COMPILES IT: `density`, which holds the member family HIERARCHY; KernelDensity's rule is asked of the unit kernel
(kernel_methods/rule_rows_kernels.mojo). The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_FIT_ROWS, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from hierarchy.rules_merges_of_rows import core_distances, merges_of_rows

comptime MERGE_LINES: StaticString = """
Birch.transform|centres|subcluster_centers_||
FeatureAgglomeration.transform|matrix||pooling_func|identity
FeatureAgglomeration.inverse_transform|matrix|||identity
AgglomerativeClustering.distances_|fitted||linkage,metric|merges
HDBSCAN.core_distances_|fitted||min_samples,min_cluster_size,metric,metric_params|core
"""


struct MergeRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 5 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return MERGE_LINES

    @staticmethod
    def through() -> String:
        return String("AgglomerativeClustering.distances_ (at most 256 rows, the merges standing) and HDBSCAN.core_distances_, fitted by ") + (
            "fit(X): HDBSCAN's probabilities_ and the lambdas of its trees have none here; fit any other on detached tensors")

    @staticmethod
    def reads_fit(word: String) -> Bool:
        return True  # (the two statements, each of the rows of the fit)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        if word == "merges":
            names.append(String("#children_"))
            dims.append([call.out_shape.count(), 2])
        return True

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        var x = s.arg(String(MEMBER_FIT_ROWS))
        if x < 0:
            return -1
        if word == "core":
            return core_distances(call, s, x)
        return merges_of_rows(s, x, s.others[0], call.text("linkage", String("ward")), call.text("metric", String("euclidean")))


def rule_rows_merges(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the merging classes to one question of the rule door (module note)."""
    return member_rows_of[MergeRules](operation, ask, made)
