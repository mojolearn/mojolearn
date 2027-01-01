# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRIES A UNIT OF THE DISTRIBUTIONS' SUMMARIES HANDS OUT (lane w822, 2026-12-24; asked with core/seam_ids_tails.mojo
SEAM_LAW_ENTRY by capi/split/front/core/seam_dists.mojo): the units dists, distsmore and distslast answer with it, each for its
range (core/law_unit_entries.mojo's form, whose note says why it names the entries themselves). Once per entry per process."""
from core.law_moments import LawMoments
from core.law_table import LawTable
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_tails import LAW_ENTRY_SUMMARY_DEVICE, LAW_ENTRY_SUMMARY_HOST
from core.split_unit import split_code_of, split_not_here
from core.stats_dist_device import dist_summary_launch_v1
from core.stats_dist_host import dist_summary_host_v1


def dists_entry_address[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](unit: StaticString, which: Int) raises -> Int:
    """The code address of entry `which` of this library's column, over the range's tables A, B and M (which the unit's root names:
    this file imports no law)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if which == LAW_ENTRY_SUMMARY_HOST:
            return split_code_of(dist_summary_host_v1[RANGE, A, B, M])
    else:
        if which == LAW_ENTRY_SUMMARY_DEVICE:
            return split_code_of(dist_summary_launch_v1[RANGE, A, B, M])
    raise split_not_here(unit, "entry " + String(which) + " on this library's column")
