# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""recsys/seam_als.mojo IN A SPLIT BUILD (lane w1422, 2027-01-01; staged over it by tools/ops/capi_split.py, overlay
"recsys/seam_als.mojo", for the front and every unit): the same name, one call of the recsys unit (capi/split/unit_recsys.mojo
answers SEAM_ALS_LISTED with the direct call). Once per fit of a sparse matrix or of ratings, and per call that makes rows or a sum of fitted factors (the single form's note). Every address is
the caller's past the call; alpha and the penalty cross as their 64 bits. Imports no recsys module."""
from std.memory import bitcast
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_RECSYS
from core.seam_ids_u3 import SEAM_ALS_LISTED


def seam_als_listed(addresses: List[Int], ints: List[Int], alpha: Float64, reg: Float64) raises:
    var words = ints.copy()
    words.append(Int(bitcast[DType.int64](alpha)))
    words.append(Int(bitcast[DType.int64](reg)))
    _ = split_unit_seam(SPLIT_UNIT_RECSYS, SEAM_ALS_LISTED, addresses, words^)
