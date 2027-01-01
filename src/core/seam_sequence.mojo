# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST DOOR'S CALLS INTO THE RECURRENT ESTIMATORS' STATE DICT (lane split-seams-a, round 3, 2026-12-08; the form of
core/seam_neural.mojo): core/member_host_door.mojo answers a Sequence estimator's state_dict (query 3) and
load_state_dict (query 4) with sequence/sequence_state_dict.mojo's bodies. In the single library these are the direct
calls, inlined (@always_inline: no call added). A split build stages capi/split/front/core/seam_sequence.mojo over this
file: the same names through the nnmodels unit's entry (core/split_unit.mojo SPLIT_OP_SEAM; ids core/seam_ids_a.mojo),
so the front compiles no recurrent layout. Once per state_dict / load_state_dict call."""
from core.abi.abi_core import MemberPlan
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.result_store import ResultArray
from sequence.sequence_state_dict import sequence_state_dict, sequence_load_state_dict


@always_inline
def seam_sequence_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                             mut result: List[ResultArray]) raises:
    """sequence/sequence_state_dict.mojo `sequence_state_dict` (once per state_dict call)."""
    sequence_state_dict(plan, record, state, result)


@always_inline
def seam_sequence_load_state_dict(plan: MemberPlan, record: MemberSchemaRecord, state: Int, keys: List[String],
                                  values: List[SchemaValue]) raises:
    """sequence/sequence_state_dict.mojo `sequence_load_state_dict` (once per load_state_dict call)."""
    sequence_load_state_dict(plan, record, state, keys, values)
