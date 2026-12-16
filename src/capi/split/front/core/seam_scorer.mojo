# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_scorer.mojo IN A SPLIT BUILD (lane seams, 2026-12-10; staged over it by tools/ops/capi_split.py,
tools/ops/capi_units.json front.overlay, for the front and every unit): the same name, one call of the metricsfn unit
(capi/split/unit_metricsfn.mojo answers SEAM_MSEL_SCORER_VALUE with `msel_scorer_value` on the caller's values by
address). Once per scored side (the single form's COST). Imports no family or stack module: the types are core's
(MetricRoute, EntryRef, core/msel_scorer_words.mojo MselScorer); the caller's values live past the call."""
from core.arena_prog_run import MetricRoute
from core.entry_table import EntryRef
from core.msel_scorer_words import MselScorer
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_METRICSFN
from core.seam_ids_w3 import SEAM_MSEL_SCORER_VALUE


def seam_msel_scorer_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer,
                           truth: Int, response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                           mut notices: List[Float64]) raises -> Float64:
    var value = Float64(0.0)
    var addresses: List[Int] = [
        Int(UnsafePointer(to=route)), Int(UnsafePointer(to=cluster)), Int(UnsafePointer(to=label_words)),
        Int(UnsafePointer(to=row)), Int(UnsafePointer(to=notices)), Int(UnsafePointer(to=value)),
    ]
    var ints: List[Int] = [truth, response, count, classes, cols, positive]
    _ = split_unit_seam(SPLIT_UNIT_METRICSFN, SEAM_MSEL_SCORER_VALUE, addresses, ints^)
    _ = len(notices)  # appended by the unit through its address
    return value
