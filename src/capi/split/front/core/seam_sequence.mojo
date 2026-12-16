# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_sequence.mojo IN A SPLIT BUILD (lane split-seams-a, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names through the nnmodels unit's entry (core/split_unit.mojo SPLIT_OP_SEAM;
capi/split/unit_nnmodels.mojo answers with the direct call). Once per state_dict / load_state_dict call. Imports no
sequence module."""
from core.member_abi import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.result_store import ResultArray
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNMODELS
from core.seam_ids_a import SEAM_SEQUENCE_STATE_DICT, SEAM_SEQUENCE_LOAD_STATE_DICT


def seam_sequence_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                             mut result: List[ResultArray]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=record)),
        Int(UnsafePointer(to=result))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNMODELS, SEAM_SEQUENCE_STATE_DICT, addresses, ints^)
    _ = plan
    _ = record
    _ = result


def seam_sequence_load_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                                  values: List[SchemaValue]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=record)),
        Int(UnsafePointer(to=keys)), Int(UnsafePointer(to=values))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNMODELS, SEAM_SEQUENCE_LOAD_STATE_DICT, addresses, ints^)
    _ = plan
    _ = record
    _ = keys
    _ = values
