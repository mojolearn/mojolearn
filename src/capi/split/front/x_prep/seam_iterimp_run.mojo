# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_iterimp_run.mojo IN A SPLIT BUILD (lane seams, 2026-12-10; staged over it by tools/ops/capi_split.py,
overlay "x_prep/seam_iterimp_run.mojo", for the front and every unit): the same name, one call of the prep unit
(capi/split/unit_prep.mojo answers SEAM_PREP_ITERIMP_RUN with the single form's body over the addresses). Once per
IterativeImputer fit or transform of the META state (the single form's note). Imports no family or stack module; the
caller keeps the call, its box, the steps and the two words alive past the call."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_w3 import SEAM_PREP_ITERIMP_RUN


def seam_meta_iterimp_run(operation: Int, call: Int, steps: Int, has_member: Bool, gil_at: Int,
                          member_at: Int) raises:
    var addresses: List[Int] = [call, steps, gil_at, member_at]
    var ints: List[Int] = [operation, 1 if has_member else 0]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_ITERIMP_RUN, addresses, ints^)
