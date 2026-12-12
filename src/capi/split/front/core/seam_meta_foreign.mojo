# SPDX-License-Identifier: Apache-2.0
"""core/seam_meta_foreign.mojo IN A SPLIT BUILD (lane meta-rest, wave 6; staged over it by tools/ops/capi_split.py,
row in tools/ops/capi_units.json): the call through the meta unit's entry (SEAM_META_PLAN_FOREIGN,
core/seam_ids_foreign.mojo; capi/split/unit_meta.mojo answers with `meta_plan_foreign`). A plan of any other family
answers at once, with no unit opened (`meta_foreign_handle`, model-free; an IterativeImputer plan too). Once per META node of a clone, save or pickle.
Imports no META member."""
from core.member_abi import MemberPlan
from core.meta_words import meta_foreign_handle
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_META
from core.seam_ids_foreign import SEAM_META_PLAN_FOREIGN


def seam_meta_plan_foreign(plan: MemberPlan) raises -> List[Int]:
    var handle = meta_foreign_handle(plan)  # 0 for an IterativeImputer plan, as the single form
    if handle == 0:
        return List[Int]()
    var answer = List[Int]()
    var addresses: List[Int] = [Int(UnsafePointer(to=answer))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(SPLIT_UNIT_META, SEAM_META_PLAN_FOREIGN, addresses, ints^)
    _ = len(answer)  # written through its address by the unit
    return answer^
