# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""compute_confusion_matrix_metric's seventeen rates and its metric names in the core (lane checks-a, 2026-12-09;
suite module, no `main`: checks/native_tests/parity_a_medimg_check.mojo runs it). From the old package's
bindings/mojolearn/tests/test_medimg_metrics.py at e8b04101e1^ (`test_confusion_matrix_metric_formulas`: the metrics
on tp 8, fp 2, tn 85, fn 5, NaN on a zero table, 'auc' refused NotImplementedError); only sensitivity had a
conformance row.

The entries are medimg/finish.mojo `mi_confusion_metric` (the body every column runs per volume) and
medimg/fn_entry.mojo `_metric_code` (MONAI's `check_confusion_matrix_metric_name`: spaces to underscores, lower case,
the aliases). The reference is MONAI's definition of each rate, computed here in float64 (P = tp + fn = 13,
N = fp + tn = 87): tpr tp/P, tnr tn/N, ppv tp/(tp+fp), npv tn/(tn+fn), fnr fn/P, fpr fp/N, fdr fp/(fp+tp),
for fn/(fn+tn), pt (sqrt(tpr (1 - tnr)) + tnr - 1) / (tpr + tnr - 1), ts tp/(tp+fn+fp), acc (tp+tn)/(P+N),
ba (tpr+tnr)/2, f1 2tp/(2tp+fn+fp), mcc (tp tn - fp fn)/sqrt((tp+fp)(tp+fn)(tn+fp)(tn+fn)), fm sqrt(ppv tpr),
bm tpr + tnr - 1, mk ppv + npv - 1; the float32 result within 2e-6 relative of it. A zero table gives NaN for every
rate. The names: 'Sensitivity', 'hit rate', 'TPR', 'youden index', 'critical_success_index' map to their rates;
'auc' is refused "NotImplementedError: <where>: the metric is not implemented.".

Every rate is an independent unit across the host cores (`check_cases`).
"""
from std.math import isnan, sqrt
from checks.native_tests.testsuite_cases import check_cases, require
from medimg.finish import (
    mi_confusion_metric, MI_CM_TPR, MI_CM_TNR, MI_CM_PPV, MI_CM_NPV, MI_CM_FNR, MI_CM_FPR, MI_CM_FDR, MI_CM_FOR,
    MI_CM_PT, MI_CM_TS, MI_CM_ACC, MI_CM_BA, MI_CM_F1, MI_CM_MCC, MI_CM_FM, MI_CM_BM, MI_CM_MK,
)
from medimg.fn_entry import _metric_code

comptime _RATES = 17


def _reference(code: Int) -> Float64:
    var tp = 8.0
    var fp = 2.0
    var tn = 85.0
    var fneg = 5.0
    var p = tp + fneg
    var n = fp + tn
    var tpr = tp / p
    var tnr = tn / n
    var ppv = tp / (tp + fp)
    var npv = tn / (tn + fneg)
    if code == MI_CM_TPR:
        return tpr
    if code == MI_CM_TNR:
        return tnr
    if code == MI_CM_PPV:
        return ppv
    if code == MI_CM_NPV:
        return npv
    if code == MI_CM_FNR:
        return fneg / p
    if code == MI_CM_FPR:
        return fp / n
    if code == MI_CM_FDR:
        return fp / (fp + tp)
    if code == MI_CM_FOR:
        return fneg / (fneg + tn)
    if code == MI_CM_PT:
        return (sqrt(tpr * (1.0 - tnr)) + tnr - 1.0) / (tpr + tnr - 1.0)
    if code == MI_CM_TS:
        return tp / (tp + fneg + fp)
    if code == MI_CM_ACC:
        return (tp + tn) / (p + n)
    if code == MI_CM_BA:
        return (tpr + tnr) / 2.0
    if code == MI_CM_F1:
        return 2.0 * tp / (2.0 * tp + fneg + fp)
    if code == MI_CM_MCC:
        return (tp * tn - fp * fneg) / sqrt((tp + fp) * (tp + fneg) * (tn + fp) * (tn + fneg))
    if code == MI_CM_FM:
        return sqrt(ppv * tpr)
    if code == MI_CM_BM:
        return tpr + tnr - 1.0
    return ppv + npv - 1.0


def rate_case(code: Int) raises:
    var got = Float64(mi_confusion_metric(code, Float32(8), Float32(2), Float32(85), Float32(5)))
    var want = _reference(code)
    require(abs(got - want) <= 2e-6 * abs(want), "rate " + String(code) + ": " + String(got) + ", the definition "
            + String(want))
    var empty = mi_confusion_metric(code, Float32(0), Float32(0), Float32(0), Float32(0))
    require(isnan(empty), "rate " + String(code) + " of a zero table: " + String(empty) + ", want NaN")


def check_confusion_rates() raises:
    check_cases("parity_a_medimg rates", _RATES, rate_case)


def check_metric_names() raises:
    var names: List[String] = ["Sensitivity", "hit rate", "TPR", "youden index", "critical_success_index", "MCC",
                               "false omission rate"]
    var codes: List[Int] = [MI_CM_TPR, MI_CM_TPR, MI_CM_TPR, MI_CM_BM, MI_CM_TS, MI_CM_MCC, MI_CM_FOR]
    for i in range(len(names)):  # small-loop(seven spellings)
        var got = _metric_code(names[i], String("w"))
        require(got == codes[i], "'" + names[i] + "' maps to " + String(got) + ", want " + String(codes[i]))
    var said = String("")
    try:
        _ = _metric_code(String("auc"), String("w"))
    except problem:
        said = String(problem)
    require(said == "NotImplementedError: w: the metric is not implemented.", "'auc': '" + said + "'")


def run_checks() raises:
    check_confusion_rates()
    check_metric_names()
