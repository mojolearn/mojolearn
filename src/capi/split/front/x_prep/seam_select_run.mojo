# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_select_run.mojo IN A SPLIT BUILD (lane seams, 2026-12-10; staged over it by tools/ops/capi_split.py,
overlay "x_prep/seam_select_run.mojo", for the front and every unit): the same name, one call of the prep unit
(capi/split/unit_prep.mojo answers SEAM_PREP_RFE_FIT with `rfe_fit_run` on the plan at the first address, assigned to
the result at the second). Once per RFE fit. Imports no family or stack module; the caller keeps the plan, the buffers
it names and the result alive past the call."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_w3 import SEAM_PREP_RFE_FIT


def seam_rfe_fit_run(plan: Int, result: Int) raises:
    var addresses: List[Int] = [plan, result]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_RFE_FIT, addresses, ints^)
