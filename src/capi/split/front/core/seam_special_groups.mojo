# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_special_groups.mojo IN A SPLIT BUILD (lane w860, 2026-12-25; staged over it by tools/ops/capi_split.py, overlay
"core/seam_special_groups.mojo", for the front and every unit): the same name, one call of the unit that compiles the kernel's
half of the groups (capi/split/unit_specialmore.mojo, unit_speciallast.mojo answer SEAM_SPECIAL_GROUP with
core/special_group_run.mojo's run on their column). Once a run (the single form's note). The call and the list of addresses
are the caller's, held past the call. Imports none of the loops."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_series import SEAM_SPECIAL_GROUP, SPECIAL_GROUPS_LATER
from core.special_elem_call import SpecialCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_SPECIALLAST, SPLIT_UNIT_SPECIALMORE


def seam_special_group[DEVICE: Bool](call: SpecialCall, group: Int, dst0: Int, rest: List[Int], out_word: Int) raises:
    comptime assert DEVICE != MEMBER_ROUTE_COLUMN_HOST, "the special functions' units answer on this library's column"
    var addresses: List[Int] = [Int(UnsafePointer(to=call)), Int(UnsafePointer(to=rest))]
    var ints: List[Int] = [dst0, out_word]
    if group < SPECIAL_GROUPS_LATER:
        _ = split_unit_seam(SPLIT_UNIT_SPECIALMORE, SEAM_SPECIAL_GROUP, addresses, ints^)
    else:
        _ = split_unit_seam(SPLIT_UNIT_SPECIALLAST, SEAM_SPECIAL_GROUP, addresses, ints^)
    _ = len(call.plan)  # read through their addresses by the call above
    _ = len(rest)
