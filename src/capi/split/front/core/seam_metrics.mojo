# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_metrics.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names through the metricsfn unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_metricsfn.mojo answers with the direct call). Once per score call; the buffers cross by address (the
caller keeps them alive past the call). Imports no metrics program."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_METRICSFN
from core.seam_ids_a import (
    SEAM_SCORE_ACCURACY, SEAM_SCORE_ACCURACY_WEIGHTED, SEAM_SCORE_R2, SEAM_SCORE_R2_WEIGHTED,
)


def _metric(seam: Int, var ints: List[Int]) raises -> Float64:
    var value = Float64(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    _ = split_unit_seam(SPLIT_UNIT_METRICSFN, seam, addresses, ints^)
    return value


def seam_score_accuracy(y_codes: Int, pred_codes: Int, n: Int) raises -> Float64:
    var ints: List[Int] = [y_codes, pred_codes, n]
    return _metric(SEAM_SCORE_ACCURACY, ints^)


def seam_score_accuracy_weighted(y_codes: Int, pred_codes: Int, n: Int, classes: Int, weights: Int) raises -> Float64:
    var ints: List[Int] = [y_codes, pred_codes, n, classes, weights]
    return _metric(SEAM_SCORE_ACCURACY_WEIGHTED, ints^)


def seam_score_r2(y: Int, pred: Int, rows: Int) raises -> Float64:
    var ints: List[Int] = [y, pred, rows]
    return _metric(SEAM_SCORE_R2, ints^)


def seam_score_r2_weighted(y: Int, pred: Int, rows: Int, cols: Int, weights: Int, wide: Bool = False,
                           each: Int = 0) raises -> Float64:
    var ints: List[Int] = [y, pred, rows, cols, weights, 1 if wide else 0, each]
    return _metric(SEAM_SCORE_R2_WEIGHTED, ints^)
