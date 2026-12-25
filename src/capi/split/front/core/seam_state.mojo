# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_state.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same name, made through the pharma unit's entry (SPLIT_OP_SEAM with SEAM_NMTRAN_VALUES; the unit answers with
nlme/state_ops_nlme.mojo `state_ops_nlme_answer`). Once per from_nmtran construction. Imports no family module."""
from core.member_schema_types import SchemaEstimator, SchemaValue
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PHARMA
from core.seam_ids_b import SEAM_NMTRAN_VALUES


def seam_nmtran_values(e: SchemaEstimator, keys: List[String], values: List[SchemaValue], mut names: List[String],
                       mut settings: List[SchemaValue]) raises -> Bool:
    var recorded = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=e)), Int(UnsafePointer(to=keys)), Int(UnsafePointer(to=values)),
                                Int(UnsafePointer(to=names)), Int(UnsafePointer(to=settings)),
                                Int(UnsafePointer(to=recorded))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PHARMA, SEAM_NMTRAN_VALUES, addresses, ints^)
    _ = e
    _ = keys
    _ = values
    _ = names
    _ = settings
    return recorded != 0
