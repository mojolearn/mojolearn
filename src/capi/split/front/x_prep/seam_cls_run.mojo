# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_cls_run.mojo IN A SPLIT BUILD (lane untangle2-map, 2026-12-09; staged over it by tools/ops/capi_split.py,
overlay "x_prep/seam_cls_run.mojo"): the same name, the whole classifier program run made by the prep unit
(core/split_unit.mojo SPLIT_OP_SEAM, id core/seam_ids_map.mojo SEAM_PREP_CLS_RUN; capi/split/unit_prep.mojo answers
with the direct call on the caller's values, read and written in place). One unit call with two small request lists
per program run (the single form's note). Imports no prep-stack module."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_map import SEAM_PREP_CLS_RUN


def seam_cls_borrowed_run_at(plan: Int, program: Int, sources: Int, scope: Int, kept: Int, done: Int) raises:
    var addresses: List[Int] = [plan, program, sources, kept, done]
    var ints: List[Int] = [scope]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_CLS_RUN, addresses, ints^)
