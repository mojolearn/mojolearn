# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one route of the distributions' summaries' entry, for a range of the laws (lane w822, 2026-12-24; core/law_ranges.mojo): the
rows files function_rows_stats_dist, function_rows_dist_further and function_rows_dist_last name it with their range, so each
compiles the loops and kernels of its laws alone. No state."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.stats_dist_entry import stats_dist_fn_entry_v1, STATS_DIST_OPERATION_COUNT
from core.stats_dist_host import stats_dist_host_v1
from core.stats_dist_device import stats_dist_device_v1

#: the compute entry's address slot of the request (THE REQUEST of core/stats_dist_entry.mojo)
comptime _DIST_COMPUTE_SLOT = 7


def dist_row[RANGE: Int]() raises -> FunctionRoute:
    """The row on this library's column: this column's compute entry of the range as its companion."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(stats_dist_fn_entry_v1, entry_ref_word(m, v, STATS_DIST_OPERATION_COUNT)))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.companion(_DIST_COMPUTE_SLOT, stats_dist_host_v1[RANGE])
    else:
        route.companion(_DIST_COMPUTE_SLOT, stats_dist_device_v1[RANGE])
    return route^
