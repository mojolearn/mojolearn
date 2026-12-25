# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w750 (2026-12-23; core/function_route.mojo THE ROUTE ROWS): the entry table
"mojolearn.optimize.search.v1" (optimize/search_fn_entry.mojo `optimize_search_fn_v1[DEVICE]`), with the column's own
optimize table "mojolearn.optimize.v1" as its companion (minimize's operations, which the older names and the global
searches run).

Wired in core/function_route_rows.mojo and in the split library's optsearch unit (tools/ops/capi_units.json;
capi/split/unit_optsearch.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from optimize.seam_inner import seam_optimize_table
from optimize.search_fn_entry import OPTIMIZE_SEARCH_ABI, OPTIMIZE_SEARCH_OPERATION_COUNT, optimize_search_fn_v1
from optimize.search_request import S_TABLE

#: the tables this file routes, for the refusal's words (one line)
comptime FN_OPTIMIZE_SEARCH_ROUTE_TABLES = "mojolearn.optimize.search.v1"


def fn_optimize_search_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == OPTIMIZE_SEARCH_ABI


def fn_optimize_search_route(table: String) raises -> FunctionRoute:
    """The row on this library's column (once per function per process, at its plan)."""
    if table != OPTIMIZE_SEARCH_ABI:
        raise Error("RuntimeError: mojolearn core: no optimize search row for table '" + table + "'")
    var word = entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, OPTIMIZE_SEARCH_OPERATION_COUNT)
    var route = FunctionRoute(EntryRef(optimize_search_fn_v1[not MEMBER_ROUTE_COLUMN_HOST], word))
    route.companion(S_TABLE, seam_optimize_table())  # (this column's; the optimize unit's in a split library)
    return route^
