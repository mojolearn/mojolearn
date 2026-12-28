# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRIC CODES THE SEARCH SCORERS' TABLE NAMES (lane seams, 2026-12-10): words moved UNCHANGED out of the metric
runs (metrics/metrics_reg_run.mojo REG_* and its two multioutput rules, metrics/mcls_classify_run.mojo LBL_* and
CNT_*, metrics/mcls_ranking_run.mojo ROC_*, metrics/metrics_cluster_table.mojo CLUSTER_OP_*),
which import them back, so the scorers' table (core/msel_scorer_words.mojo, shared by the model-selection code and the
metrics' scorer value) names them without importing a metric run (the rule-b edges model_selection/msel_scorer_run.mojo
-> metrics/*, layer-ens-audit.md 'Owed'). Words and two pure rules over a code; no import, no state."""


# ---------------------------------------------------------------- one metric over typed buffers
#: `reg_metric_run`'s metrics (the search scorers' regression family).
comptime REG_R2 = 0
comptime REG_MSE = 1
comptime REG_MAE = 2
comptime REG_RMSE = 3
comptime REG_MSLE = 4
comptime REG_RMSLE = 5
comptime REG_MAPE = 6
comptime REG_MEDAE = 7
comptime REG_EXPLAINED_VARIANCE = 8
comptime REG_MAX_ERROR = 9
comptime REG_POISSON = 10
comptime REG_GAMMA = 11
comptime REG_D2_ABSOLUTE = 12
#: Lane mf-score8 (appended): the metrics with an alpha or a power of their
#: own (bindings/metrics_reg_door.mojo `metrics_reg_operation`'s PINBALL,
#: TWEEDIE, D2_TWEEDIE and D2_PINBALL rows).
comptime REG_PINBALL = 13
comptime REG_TWEEDIE = 14
comptime REG_D2_TWEEDIE = 15
comptime REG_D2_PINBALL = 16
#: Lane mf-score8: the multioutput rules of a 1-D target as words
#: (`_reg_new`'s `mo`): the metric's default 'uniform_average', 'raw_values',
#: 'variance_weighted' (r2_score and explained_variance_score only).
comptime REG_MO_UNIFORM = 0
comptime REG_MO_RAW = 1
comptime REG_MO_VARIANCE = 2
#: Lane typed-core-L8: d binary64 custom weights (the door's `mo == "custom"`).
comptime REG_MO_CUSTOM = 3
#: Lane typed-core-L8: regression_report, the mean squared error, the mean
#: absolute error and the R^2 score of one program (`reg_report_run`).
comptime REG_REPORT = 17


def reg_metric_takes_multioutput(metric: Int) -> Bool:
    """Lane mf-score8: the metrics whose public signature has `multioutput`
    (python/mojolearn/_native_msel_metric_plans.py): all but max_error and
    the Tweedie family (mean_tweedie_deviance, its poisson / gamma forms and
    d2_tweedie_score)."""
    return not (metric == REG_MAX_ERROR or metric == REG_POISSON or metric == REG_GAMMA or metric == REG_TWEEDIE
                or metric == REG_D2_TWEEDIE)


def reg_metric_takes_variance(metric: Int) -> Bool:
    """Lane mf-score8: the metrics `_reg_new` lets take 'variance_weighted'
    (its `variance_ok`): r2_score and explained_variance_score."""
    return metric == REG_R2 or metric == REG_EXPLAINED_VARIANCE


# ---------------------------------------------------------------- one label metric over typed codes
#: `label_metric_run`'s metrics (the search scorers' label family).
comptime LBL_JACCARD = 0
comptime LBL_BALANCED = 1
comptime LBL_PRECISION = 2
comptime LBL_RECALL = 3
comptime LBL_F1 = 4
comptime LBL_MCC = 5
#: cls_epi AVG codes (`_epi_codes`): micro, the plain (macro) mean, weighted;
#: (lane mf-score6) 0 the per-label values (average=None, x_metrics/cls_epi.mojo AVG_NONE).
comptime LBL_NONE = 0
comptime LBL_MICRO = 1
comptime LBL_MACRO = 2
comptime LBL_WEIGHTED = 3

#: `label_count_run`'s answers (the COUNT slot's words the doors read).
comptime CNT_LOSS = 0       # f64 at +6: the normalized loss (zero_one normalize=True, hamming_loss)
comptime CNT_COUNT = 1      # zero_one normalize=False: i32 at +10 (counts) or f64 at +4 (weighted)
#: lane mf-score8: accuracy_score normalize=False, the door's `accuracy_count`
#: (bindings/mcls_classify_door.mojo `_accuracy`): i32 at +1 (counts) or f64 at +2 (weighted)
comptime CNT_CORRECT = 3


# ---------------------------------------------------------------- roc_auc over typed scores
#: `roc_auc_run`'s problems (the search scorers' ranking family).
comptime ROC_BINARY = 0
comptime ROC_OVR = 1
comptime ROC_OVR_WEIGHTED = 2
comptime ROC_OVO = 3
comptime ROC_OVO_WEIGHTED = 4
#: Lane mf-score8: the one-vs-rest averages the table does not name.
comptime ROC_OVR_MICRO = 5
comptime ROC_OVR_NONE = 6


# ---------------------------------------------------------------- the cluster table's operations
#: metrics/metrics_cluster_table.mojo's operations and their count (its module note says what each does). Here whole
#: (lane w718), so a route that only names the entry's size compiles none of the table. The label-pair ones first:
comptime CLUSTER_OP_RAND = 0
comptime CLUSTER_OP_ADJUSTED_RAND = 1
comptime CLUSTER_OP_MUTUAL_INFO = 2
comptime CLUSTER_OP_HOMOGENEITY = 3
comptime CLUSTER_OP_COMPLETENESS = 4
comptime CLUSTER_OP_V_MEASURE = 5
comptime CLUSTER_OP_FOWLKES_MALLOWS = 6
comptime CLUSTER_OP_HCV = 7
comptime CLUSTER_OP_SILHOUETTE = 8
# lane typed-core-L8 wave 4f: entropy, kl_divergence and trustworthiness's host-input route (the bodies of the
# bindings' by-name exports, deleted).
comptime CLUSTER_OP_ENTROPY = 9
comptime CLUSTER_OP_KL_DIVERGENCE = 10
comptime CLUSTER_OP_TRUSTWORTHINESS = 11
# lane typed-core-L8 wave 4f: binary roc_auc_score and precision_recall_curve's host-input route.
comptime CLUSTER_OP_ROC_AUC = 12
comptime CLUSTER_OP_PR_CURVE = 13
# lane FW-MS, wave 6: confusion_matrix and precision_recall_fscore's host-input route (the bodies of the bindings'
# by-name exports, deleted; appended, 0 .. 13 unchanged).
comptime CLUSTER_OP_CONFUSION = 14
comptime CLUSTER_OP_PRF = 15
# lane XG-A, wave 7b (the GIL-window decision, option (a)): the two-phase form of SILHOUETTE, KL_DIVERGENCE,
# TRUSTWORTHINESS, ROC_AUC and PR_CURVE (appended, 0 .. 15 unchanged; the table's note "Two-phase operations").
comptime CLUSTER_OP_LOAD = 16
comptime CLUSTER_OP_ON_LOADED = 17
comptime CLUSTER_OP_FREE = 18
# (2026-12-17) the device-input form of the kernel entries (the table's note "CLUSTER_OP_SLOTS"; appended, 0 .. 18
# unchanged)
comptime CLUSTER_OP_SLOTS = 19
# lane w1046: mutual_info_score's contingency= (the table's note "CLUSTER_OP_MI_COUNTS"; appended, 0 .. 19 unchanged)
comptime CLUSTER_OP_MI_COUNTS = 20
comptime CLUSTER_OPERATION_COUNT = 21
