# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S CALLS INTO THE METRICS (lane split-seams-a, round 3, 2026-12-08; the form of core/seam_neural.mojo):
a composed score's metric (core/member_host_door.mojo `_score_composed`: PREDICT into a core buffer, then one of
core/member_score.mojo's programs). In the single library these are the direct calls, inlined (@always_inline: the same
code as before, no call added). A split build stages capi/split/front/core/seam_metrics.mojo over this file: the same
names through the metricsfn unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; ids core/seam_ids_a.mojo), so the front
compiles no metrics program (gp_native_score, metrics_reg_run, x_metrics, metrics/host). Buffers cross by address.

Once per score call (never per row: the programs split their passes over the host's cores in the unit as before)."""
from metricsfn.member_score import (
    member_score_accuracy, member_score_accuracy_weighted, member_score_r2_weighted,
)


@always_inline
def seam_score_accuracy(y_codes: Int, pred_codes: Int, n: Int, wide: Bool = False) raises -> Float64:
    """core/member_score.mojo `member_score_accuracy` (once per score call); `wide`: the predicted codes are int64."""
    if wide:
        return member_score_accuracy[DType.int64](y_codes, pred_codes, n)
    return member_score_accuracy(y_codes, pred_codes, n)


@always_inline
def seam_score_accuracy_weighted(y_codes: Int, pred_codes: Int, n: Int, classes: Int, weights: Int,
                                 columns: Int = 1) raises -> Float64:
    """core/member_score.mojo `member_score_accuracy_weighted` (once per score call); `columns`: codes in slots, so many a row."""
    return member_score_accuracy_weighted(y_codes, pred_codes, n, classes, weights, columns)


@always_inline
def seam_score_r2_weighted(y: Int, pred: Int, rows: Int, cols: Int, weights: Int, wide: Bool = False,
                           each: Int = 0) raises -> Float64:
    """metricsfn/member_score.mojo `member_score_r2_weighted` (once per score call; a boosted fit's stages in one)."""
    return member_score_r2_weighted(y, pred, rows, cols, weights, wide, each)
