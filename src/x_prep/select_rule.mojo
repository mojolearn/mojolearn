# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FEATURE SELECTORS' SELECTION RULES (lane w550-a2, 2026-12-20): which columns a fitted selector keeps, from the
d per-feature scores, p-values or importances its fit computed. ONE BODY for every selector that keeps columns by a
threshold rule: the univariate selectors of the Select member (x_prep/select_member.mojo: SelectPercentile, SelectFpr,
SelectFdr, SelectFwe and GenericUnivariateSelect, whose modes are these rules; SelectKBest's and GenericUnivariateSelect
mode='k_best''s top-k is the device stage of the same scoring program, x_prep/prep_encode_select_run.mojo
`score_topk_stage`). SelectFromModel's importance rule is core/select_model_rule.mojo's.

scikit-learn 1.9.1, sklearn/feature_selection/_univariate_selection.py, rule by rule:
  percentile  SelectPercentile._get_support_mask: 100 keeps every feature, 0 none; else the scores with NaN as the
              dtype's lowest value (`_clean_nans`), threshold = numpy's percentile (method 'linear') at 100 - p, keep
              scores > threshold, then of the features whose score equals the threshold the first
              int(d * p / 100) - kept ones in feature order, Python's slice rule (a negative stop counts from the end)
  fpr         SelectFpr: p-value < alpha
  fdr         SelectFdr: the Benjamini-Hochberg step-up at alpha, in scikit-learn's own statements:
              `pvalues_ <= max(sv[sv <= float(alpha) / d * arange(1, d + 1)])`. Not through the adjusted p-values of
              stats.false_discovery_control (core/padjust64.mojo): that body rounds p * d / i where scikit-learn rounds
              (alpha / d) * i, so the two part on a p-value within one rounding of its rank's cut; a selection is a
              different operation from an adjustment, and scikit-learn's selection is the contract here. A NaN p-value
              is never kept.
  fwe         SelectFwe: p-value < alpha / d

ARITHMETIC: every decision is over the float32 words the device programs produced (the same on every column), in a
fixed order: float64 products pinned (checks/numerics.mojo `identical_mul64`), the
percentile through x_prep/order_quantile.mojo (soft float64 index, pinned float32
interpolation), the sorts through core/host_sort64.mojo (stable by value then index: one permutation on every host).
So the kept columns are the same on the host column and on every GPU vendor.

COST: once per fit, over the d features (feature metadata, after the scoring program): one stable sort of d keys at
most and a few passes; nothing per row or element. The host is right for it: d words, decided once, as the fitted
support mask the transform then reads (the device's top-k mask is read back the same way). No state.
"""
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.select_model_rule import select_sorted_words
from x_prep.common import FP
from x_prep.order_quantile import order_quantile, ORDER_LINEAR

#: the univariate selection modes (GenericUnivariateSelect's `mode` spellings, in its order of the schema's codes)
comptime SELECT_MODE_PERCENTILE = 0
comptime SELECT_MODE_K_BEST = 1
comptime SELECT_MODE_FPR = 2
comptime SELECT_MODE_FDR = 3
comptime SELECT_MODE_FWE = 4

#: numpy's finfo(float32).min, `_clean_nans`' word for a NaN score
comptime _F32_LOWEST = Float32(-3.4028234663852886e38)


def _percentile_support(percentile: Float64, scores: List[Float32], d: Int, mut support: List[Float32]):
    """SelectPercentile's rule (module note) into `support` (d zeros on entry)."""
    if d == 0 or percentile == 0.0:
        return
    if percentile == 100.0:
        for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
            support[j] = Float32(1)
        return
    var clean = List[Float32](length=d, fill=Float32(0))
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        var s = scores[j]
        clean[j] = _F32_LOWEST if s != s else s
    var ordered = select_sorted_words(clean, d)
    # numpy: percentile(a, q) divides q by 100 in float64 (np.true_divide), then the 'linear' virtual index
    var q = (100.0 - percentile) / 100.0
    var threshold = order_quantile(FP(unsafe_from_address=Int(ordered.unsafe_ptr())), 0, d,
                                   bitcast[DType.uint64](q), ORDER_LINEAR)
    _ = len(ordered)  # read by the quantile through its address
    var kept = 0
    var ties = List[Int]()
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        if clean[j] > threshold:
            support[j] = Float32(1)
            kept += 1
        elif clean[j] == threshold:
            ties.append(j)
    if len(ties) == 0:
        return
    # max_feats = int(len(scores) * percentile / 100): Python's float64 product (pinned), quotient, truncation
    var max_feats = Int(identical_mul64(Float64(d), percentile) / 100.0)
    var stop = max_feats - kept
    # ties[:stop]: a negative stop counts from the end (Python's slice rule)
    var take = stop if stop >= 0 else len(ties) + stop
    take = max(0, min(take, len(ties)))
    for t in range(take):  # driver-loop: over the kept ties (feature metadata)
        support[ties[t]] = Float32(1)


def _fdr_support(alpha: Float64, pvalues: List[Float32], d: Int, mut support: List[Float32]):
    """SelectFdr's rule (module note), scikit-learn's own statements into `support` (d zeros on entry): the p-values
    sorted (a NaN sorts last and passes no compare), the cut of rank i = (alpha / d) * i (one quotient, then one pinned
    product per rank, as numpy's `float(alpha) / n_features * arange(1, n + 1)`), the largest sorted p-value at or
    below its cut, and every p-value at or below that one kept."""
    if d == 0:
        return
    var finite = List[Float32](capacity=d)
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        var v = pvalues[j]
        if v == v:
            finite.append(v)
    var m = len(finite)
    if m == 0:
        return
    var ordered = select_sorted_words(finite, m)
    var per_rank = alpha / Float64(d)
    var found = False
    var largest = Float64(0)
    for i in range(m):  # driver-loop: over the sorted p-values (feature metadata, once per fit)
        var p = Float64(ordered[i])
        if p <= identical_mul64(per_rank, Float64(i + 1)):
            if not found or p > largest:
                largest = p
            found = True
    if not found:
        return
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        if Float64(pvalues[j]) <= largest:
            support[j] = Float32(1)


def select_univariate_support(mode: Int, param: Float64, scores: List[Float32], pvalues: List[Float32],
                              d: Int) raises -> List[Float32]:
    """The fitted support mask (1.0 kept, 0.0 dropped, d words) of univariate mode `mode` at `param` (the percentile,
    or alpha) over the fit's d scores and p-values (`pvalues` empty: the score function returns none, which the
    p-value modes refuse in scikit-learn's words). Mode k_best is the device's top-k stage, never asked here."""
    var support = List[Float32](length=max(d, 1), fill=Float32(0))
    if mode == SELECT_MODE_PERCENTILE:
        _percentile_support(param, scores, d, support)
        return support^
    if mode != SELECT_MODE_FPR and mode != SELECT_MODE_FDR and mode != SELECT_MODE_FWE:
        raise Error("mojolearn: internal error (please report it): no univariate selection rule " + String(mode) + " (k_best is the top-k stage)")
    if len(pvalues) != d:
        # scikit-learn sets pvalues_ None for a score function that returns scores only; these modes then read it
        if mode == SELECT_MODE_FPR:
            raise Error("TypeError: '<' not supported between instances of 'NoneType' and 'float'")
        raise Error("TypeError: object of type 'NoneType' has no len()")
    if mode == SELECT_MODE_FDR:
        _fdr_support(param, pvalues, d, support)
        return support^
    # fpr: p < alpha; fwe: p < alpha / d (one correctly rounded quotient)
    var cut = param if mode == SELECT_MODE_FPR else param / Float64(d)
    for j in range(d):  # driver-loop: over the features (feature metadata, once per fit)
        if Float64(pvalues[j]) < cut:
            support[j] = Float32(1)
    return support^


# (SelectFromModel's rule, `select_importance_norm`, `select_threshold` and `select_model_support`, moved by lane w931a to
# core/select_model_rule.mojo, which the prep units and the trees unit both import)
