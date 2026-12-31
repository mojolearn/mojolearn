# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE METRICS (lane w1110c; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE):
`rule_rows_metrics(operation, ask, made)`, the answers of the derivative rules of metrics' errors, scores and losses
(metricsfn/rules_metrics.mojo, 8886 .. 8889), of the scores of clusterings and rankings (metricsfn/rules_scores.mojo, 21101), of auc and kl_divergence (metricsfn/rules_areas.mojo, 8966), of
the scores of predicted classes and of the curves of scores in the sample weights (metricsfn/rules_counts.mojo, 22340; rules_curves.mojo, 22341) and of
the calibration curve (metricsfn/rules_calibration.mojo, 21787), as autograd/rule_family.mojo asks a family for them. The pairwise distances and
kernels of metrics are spatial/rule_rows_spatial.mojo's, whose table answers them.

WHICH UNIT COMPILES IT: `metricsfn`, the one that holds the tables mojolearn.metrics.functions.v1, .regression.v1, .curves.v1 and
.ranking.v1 (metricsfn/function_rows_metrics.mojo, function_rows_f1.mojo) and model_selection's functions (mojolearn.msel.functions.v1),
which have no rule: why, in words, for the cross-validation tools of the unit mselcv too (capi/split/front/autograd/rule_rows.mojo
`_beside`); the single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.function_rule_state import RuleStatement, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from metricsfn.rules_areas import AREAS_RULE, areas_rule
from metricsfn.rules_calibration import CALIBRATION_RULE, calibration_state, calibration_words
from metricsfn.rules_counts import COUNTS_RULE, counts_find, counts_state, counts_words
from metricsfn.rules_curves import CURVES_RULE, curves_find, curves_reads, curves_state, curves_words
from metricsfn.rules_metrics import (
    FN_RULE_METRICS_FIRST, FN_RULE_METRICS_LAST, fn_metrics_find, fn_metrics_rule, fn_metrics_words,
)
from metricsfn.rules_scores import SCORES_FIRST, scores_find, scores_state, scores_words


struct MetricRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "calibration.calibration_curve":
            return CALIBRATION_RULE
        if name == "metrics.auc" or name == "metrics.kl_divergence":
            return AREAS_RULE
        var rule = scores_find(name)
        if rule < 0:
            rule = counts_find(name)
        if rule < 0:
            rule = curves_find(name)
        return rule if rule >= 0 else fn_metrics_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return ((rule >= FN_RULE_METRICS_FIRST and rule <= FN_RULE_METRICS_LAST) or rule == SCORES_FIRST
                or rule == CALIBRATION_RULE or rule == AREAS_RULE or rule == COUNTS_RULE or rule == CURVES_RULE)

    @staticmethod
    def words(name: String) raises -> String:
        if name == "model_selection.train_test_split":  # (it has a rule, and its words: resample/rules_drawn.mojo)
            return String("")
        if name.startswith("model_selection.cross_val") or name.endswith("_curve") and name.startswith("model_selection."):
            # (autograd/member_compose_folds.mojo takes them apart)
            return String(". Its gradient is that of the estimator's own fits, predictions and scores, in X and y, with the folds standing")
        if name == "model_selection.scorer_call":
            return String(". Its gradient is that of the estimator's own answer and of the metric, in X, y and sample_weight")
        if name.startswith("model_selection."):
            return String(". Its answer is that of fitted estimators: record their fit, predict and the score")
        return fn_metrics_words(name) + scores_words(name) + calibration_words(name) + counts_words(name) + curves_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return areas_rule(call, r) if rule == AREAS_RULE else fn_metrics_rule(rule, call, r)

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule == SCORES_FIRST or rule == CALIBRATION_RULE or rule == COUNTS_RULE or rule == CURVES_RULE

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        # (a setting given as a tensor: a score has no rule then; the curve's refusal names the setting)
        return stated_reads_all(call, rule != CALIBRATION_RULE)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == CURVES_RULE:
            curves_reads(call, outputs, dims)  # (the thresholds the call itself answered)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == COUNTS_RULE:
            return counts_state(call, s)
        if rule == CURVES_RULE:
            return curves_state(call, s)
        return scores_state(call, s) if rule == SCORES_FIRST else calibration_state(call, s)


def rule_rows_metrics(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the metrics' rules to one question of the rule door (module note)."""
    return rule_rows_of[MetricRules](operation, ask, made)
