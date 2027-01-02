# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""composed/seam_composed.mojo IN A SPLIT BUILD (lane w1474; staged over it by tools/ops/capi_split.py, overlay "composed/seam_composed.mojo", for
the front and every unit): the same name, one call of the composed unit (capi/split/unit_composed.mojo), which reads the caller's ComposedAsk where
it stands. Both libraries compile the one definition of that struct (core/composed_ask.mojo, words alone). Once per call. Imports no evaluator."""
from core.composed_ask import ComposedAsk
from core.seam_ids_composed import SEAM_COMPOSED_RUN
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_COMPOSED


def seam_composed(ask: ComposedAsk) raises:
    var at: List[Int] = [Int(Pointer(to=ask))]
    var words = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_COMPOSED, SEAM_COMPOSED_RUN, at, words^)
    _ = len(ask.arrays)  # (read through its address during the call)
