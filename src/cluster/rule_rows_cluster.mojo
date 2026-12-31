# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF cluster (lane w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_cluster(operation, ask, made)`, the answers of the derivative rules of cluster.estimate_bandwidth and cluster.vq.whiten
(cluster/rules_bandwidth.mojo, 21797 and 21798), and of the clusterings with their clusters standing (cluster/rules_groups.mojo, 22342), as
autograd/rule_family.mojo asks a family for them.

WHICH UNIT COMPILES IT: `cluster`, the one that holds the tables mojolearn.cluster.functions.v1 and mojolearn.vq.functions.v1
(cluster/function_rows_cluster.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from cluster.rules_bandwidth import BANDWIDTH_RULE, bandwidth_state, cluster_words, whiten_rule
from cluster.rules_groups import GROUPS_RULE, groups_find, groups_outputs, groups_state, groups_words

#: cluster.vq.whiten's number (audit w1106j: it was 8967, which pde/rules_linear_steps.mojo has)
comptime WHITEN_RULE = 21798


struct ClusterRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "cluster.estimate_bandwidth":
            return BANDWIDTH_RULE
        return WHITEN_RULE if name == "cluster.vq.whiten" else groups_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == BANDWIDTH_RULE or rule == WHITEN_RULE or rule == GROUPS_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return cluster_words(name) + groups_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return whiten_rule(call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == BANDWIDTH_RULE or rule == GROUPS_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == GROUPS_RULE:
            groups_outputs(call, outputs, dims)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return groups_state(call, s) if rule == GROUPS_RULE else bandwidth_state(call, s)


def rule_rows_cluster(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of cluster's rules to one question of the rule door (module note)."""
    return rule_rows_of[ClusterRules](operation, ask, made)
