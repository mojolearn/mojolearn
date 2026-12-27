# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_law_fit.mojo IN A SPLIT BUILD (lane w961a, 2026-12-27; staged over it by tools/ops/capi_split.py, overlay
"x_prep/seam_law_fit.mojo", for the front and every unit): the same name, one call of the unit statfit (capi/split/unit_statfit.mojo
answers SEAM_LAW_FIT with the direct call), which holds the distributions' fits already. Once per goodness_of_fit call that fits
its data. The sample, the asked bits and the parameter row are host addresses the caller holds past the call. Imports no x_prep
module."""
from core.seam_ids_series import SEAM_LAW_FIT
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_STATFIT


def seam_law_fit(d: Int, data: Int, n: Int, asked: Int, row: Int) raises:
    var addresses: List[Int] = [data, asked, row]
    var ints: List[Int] = [d, n]
    _ = split_unit_seam(SPLIT_UNIT_STATFIT, SEAM_LAW_FIT, addresses, ints^)
