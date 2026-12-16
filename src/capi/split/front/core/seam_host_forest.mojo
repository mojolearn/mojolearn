# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_host_forest.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same name, made through the trees unit's entry (SPLIT_OP_SEAM with SEAM_HOST_FOREST_NEW;
the unit answers with core/host_forest_admit.mojo `host_forest_admit_answer`). Once per construction. Imports no
family module."""
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaEstimator, SchemaValue
from core.member_host_door import MemberNamed
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_TREES
from core.seam_ids_b import SEAM_HOST_FOREST_NEW


def seam_host_forest_new_named(index: Int, e: SchemaEstimator, keys: List[String],
                               values: List[SchemaValue]) raises -> MemberNamed:
    var made = MemberNamed(MemberPlan(), 0, MemberSchemaRecord())
    var addresses: List[Int] = [Int(UnsafePointer(to=e)), Int(UnsafePointer(to=keys)), Int(UnsafePointer(to=values)),
                                Int(UnsafePointer(to=made))]
    var ints: List[Int] = [index]
    _ = split_unit_seam(SPLIT_UNIT_TREES, SEAM_HOST_FOREST_NEW, addresses, ints^)
    _ = e
    _ = keys
    _ = values
    return made^
