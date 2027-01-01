# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The one route of the tail table's entry, for a range of the laws (lane w822, 2026-12-24; core/law_ranges.mojo): the rows files
function_rows_special_tails, function_rows_tails_further and function_rows_tails_last name it with their range, so each compiles
the loops and kernels of its laws alone. They name the range's tables too (core/law_table.mojo: A, then B, the same one where the
range has one) and its team's launch (core/dist_method_loop.mojo `RangeTeam`), so a unit compiles no other range's law files. No
state."""
from core.dist_method_loop import RangeTeam
from core.law_table import LawTable
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.special_tails_entry import special_tails_fn_entry_v1, SPECIAL_TAILS_OPERATION_COUNT
from core.special_tails_host import special_tails_host_v1
from core.special_tails_device import special_tails_device_v1

#: the compute entry's address slot of the request (THE REQUEST of core/special_tails_entry.mojo)
comptime _COMPUTE_SLOT = 6


def tails_row[RANGE: Int, A: LawTable, B: LawTable, Team: RangeTeam, LATER: StaticString]() raises -> FunctionRoute:
    """The row on this library's column: this column's compute entry of the range as its companion. LATER: the names of the laws
    added later where the range holds them, else "" (core/law_later.mojo)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    var route = FunctionRoute(EntryRef(special_tails_fn_entry_v1[LATER], entry_ref_word(m, v, SPECIAL_TAILS_OPERATION_COUNT)))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        route.companion(_COMPUTE_SLOT, special_tails_host_v1[RANGE, A, B])
    else:
        route.companion(_COMPUTE_SLOT, special_tails_device_v1[RANGE, A, B, Team])
    return route^
