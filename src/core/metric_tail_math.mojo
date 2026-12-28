# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TWO FORMULAS THE METRICS FINISH WITH, one body each for the device's tails (x_metrics/rank_epi.mojo) and the host's
(metrics/mcls_ranking_run.mojo, metrics/mcls_multilabel_run.mojo): binary64 words as integer arithmetic
(core/soft_f64.mojo), so an Apple GPU, NVIDIA, AMD and every host compute one word.

  partial_auc64      roc_auc_score's max_fpr: the area up to it, interpolated at it and standardized by McClish
  share_log_cost64   d2_log_loss_score's denominator: what one label costs when its own share is its probability

A leaf: imports core/soft_f64.mojo alone; no launch, no allocation, no state."""
from core.soft_f64 import (
    SF64_ONE, SF64_ZERO, sf64_add, sf64_div, sf64_gt, sf64_log, sf64_lt, sf64_mul, sf64_neg, sf64_sub,
)

comptime _HALF64 = UInt64(0x3FE0000000000000)
#: 2^-23 (float32's epsilon) and 1 - 2^-23, between which scikit-learn clips float32 probabilities.
comptime _EPS32 = UInt64(0x3E80000000000000)
comptime _ONE_M_EPS32 = UInt64(0x3FEFFFFFC0000000)


@always_inline
def partial_auc64(whole: UInt64, F: UInt64, T: UInt64, a: UInt64, b: UInt64, u: UInt64, v: UInt64,
                  max_fpr: UInt64) -> UInt64:
    """`whole`: the area over the points at or below `max_fpr`. (a, u) the counts of false and true positives of the last
    of them, (b, v) those of the next point, F and T the totals."""
    var x0 = sf64_div(a, F)
    var y0 = sf64_div(u, T)
    var run = sf64_sub(sf64_div(b, F), x0)
    var left = sf64_sub(max_fpr, x0)
    var yi = y0
    if (run << UInt64(1)) != UInt64(0):
        yi = sf64_add(y0, sf64_div(sf64_mul(left, sf64_sub(sf64_div(v, T), y0)), run))
    var part = sf64_add(whole, sf64_mul(sf64_mul(left, sf64_add(yi, y0)), _HALF64))
    var least = sf64_mul(sf64_mul(_HALF64, max_fpr), max_fpr)
    return sf64_mul(_HALF64, sf64_add(SF64_ONE, sf64_div(sf64_sub(part, least), sf64_sub(max_fpr, least))))


@always_inline
def share_log_cost64(held: UInt64, total: UInt64) -> UInt64:
    """held x -log(held / total), the share clipped as a probability is; 0 for a label nothing holds."""
    if (held << UInt64(1)) == UInt64(0):
        return SF64_ZERO
    var r = sf64_div(held, total)
    if sf64_lt(r, _EPS32):
        r = _EPS32
    if sf64_gt(r, _ONE_M_EPS32):
        r = _ONE_M_EPS32
    return sf64_mul(held, sf64_neg(sf64_log(r)))
