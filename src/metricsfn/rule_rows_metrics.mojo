# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE METRICS (lane w1110c; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_metrics(operation, ask, made)`, the answers of the derivative rules of metrics' errors, scores and losses
(metricsfn/rules_metrics.mojo, 8886 .. 8889), as autograd/rule_family.mojo asks a family for them. The pairwise distances and
kernels of metrics are spatial/rule_rows_spatial.mojo's, whose table answers them.

WHICH UNIT COMPILES IT: `metricsfn`, the one that holds the tables mojolearn.metrics.functions.v1, .regression.v1 and .ranking.v1
(metricsfn/function_rows_metrics.mojo, function_rows_f1.mojo); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from metricsfn.rules_metrics import (
    FN_RULE_METRICS_FIRST, FN_RULE_METRICS_LAST, fn_metrics_find, fn_metrics_rule, fn_metrics_words,
)


struct MetricRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return fn_metrics_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= FN_RULE_METRICS_FIRST and rule <= FN_RULE_METRICS_LAST

    @staticmethod
    def words(name: String) raises -> String:
        return fn_metrics_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return fn_metrics_rule(rule, call, r)


def rule_rows_metrics(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the metrics' rules to one question of the rule door (module note)."""
    return rule_rows_of[MetricRules](operation, ask, made)
