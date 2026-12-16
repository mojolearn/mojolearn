# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_capi_results.mojo IN A SPLIT BUILD (lane untangle-front, 2026-12-09; staged over it by
tools/ops/capi_split.py): the same names, each through the entry of the unit that holds the family (core/split_unit.mojo
SPLIT_OP_SEAM; ids and layouts core/seam_ids_front.mojo; the units answer with the direct call:
conformal/front_seam_answer.mojo, transformer/front_seam_answer.mojo). Once per read of the attribute. Imports no
family module."""
from core.member_abi import MemberPlan
from core.member_state_entry import MemberStatePtr
from core.result_store import ResultArray
from core.member_families import MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_LM_CAUSAL
from core.split_unit import split_unit_seam
from core.split_unit_map_families import split_unit_of_family
from core.seam_ids_front import SEAM_CONFORMAL_HELD, SEAM_CAUSAL_BLOCKS


def seam_conformal_held_result(plan: MemberPlan, state: Int, name: String) raises -> List[ResultArray]:
    var out = List[ResultArray]()
    var addresses: List[Int] = [Int(UnsafePointer(to=plan)), Int(UnsafePointer(to=name)), Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_CONFORMAL), SEAM_CONFORMAL_HELD, addresses, ints^)
    _ = plan
    _ = name
    return out^


def seam_causal_blocks_result(entry: MemberStatePtr, handle: Int) raises -> List[ResultArray]:
    var out = List[ResultArray]()
    var addresses: List[Int] = [Int(UnsafePointer(to=out))]
    var ints: List[Int] = [Int(entry), handle]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_LM_CAUSAL), SEAM_CAUSAL_BLOCKS, addresses, ints^)
    return out^
