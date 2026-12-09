# SPDX-License-Identifier: Apache-2.0
"""core/seam_split.mojo IN A SPLIT BUILD (lane split-seams-b, 2026-12-08; staged over it by tools/ops/capi_split.py):
the same name, through the entry of the unit that holds the SPLIT family (SPLIT_OP_SEAM with SEAM_SPLIT_SPEC; the unit
answers with core/split_member.mojo `split_member_answer`). Once per construction that reads a splitter cv. Imports
no family module."""
from core.msel_split_words import MselSplitSpec  # lane untangle-front (rule d: was model_selection/msel_split_spec_run)
from core.member_families import MEMBER_FAMILY_SPLIT
from core.split_unit import split_unit_seam
from core.split_unit_map import split_unit_of_family
from core.seam_ids_b import SEAM_SPLIT_SPEC


def seam_split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    var spec = MselSplitSpec()
    var addresses: List[Int] = [Int(UnsafePointer(to=spec))]
    var ints: List[Int] = [handle]
    _ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_SPLIT), SEAM_SPLIT_SPEC, addresses, ints^)
    return spec^
