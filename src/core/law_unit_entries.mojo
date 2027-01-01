# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRIES A UNIT OF THE TAIL TABLE HANDS OUT (lane w822, 2026-12-24; asked with core/seam_ids_tails.mojo SEAM_LAW_ENTRY by
capi/split/front/core/seam_tails.mojo): the units tails, tailsmore and tailslast answer with it, each for its range. It names the
entries themselves, never core/seam_tails.mojo's names: a split build stages the split form over that file in every unit, so those
would ask this unit again. Each entry is referenced only on its column. Once per entry per process."""
from core.dist_method_loop import RangeTeam
from core.law_ranges import LAW_RANGES
from core.law_table import LawTable
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_tails import LAW_ENTRY_METHOD_DEVICE, LAW_ENTRY_METHOD_HOST
from core.special_tails_device import dist_method_device_v1
from core.special_tails_host import dist_method_host_v1
from core.split_law_entries import SPLIT_LAW_RANGES
from core.split_unit import split_code_of, split_not_here


def tails_entry_address[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam](unit: StaticString, which: Int) raises -> Int:
    """The code address of entry `which` of this library's column, over the range's tables A and B and its `Team` (which the unit's
    root names: this file imports no law)."""
    comptime assert SPLIT_LAW_RANGES == LAW_RANGES, "core/split_law_entries.mojo restates core/law_ranges.mojo's count"
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == LAW_ENTRY_METHOD_HOST:
            return split_code_of(dist_method_host_v1[RANGE, A, B])
    else:
        if which == LAW_ENTRY_METHOD_DEVICE:
            return split_code_of(dist_method_device_v1[RANGE, A, B, Team])
    raise split_not_here(unit, "entry " + String(which) + " on this library's column")
