# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the causal functions (lane untangle2-meta, 2026-12-09, OWED O6 of untangle-series-stats:
SPLIT out of conformal/function_rows_f6a.mojo with its statements unchanged, so the causal table, a stats-family table,
sits in the stats unit's rows and the conformal / resample tables in the meta unit's; core/function_route.mojo THE
ROUTE ROWS). One core entry for both columns that runs the causal request on the column's RUN entry, which the row
names by address as its companion:

  table                               entry                                      companion slot  CPU column / GPU column
  mojolearn.causal.functions.v1       causal/fn_entry.mojo causal_fn_entry_v1         17     causal/host_entry.mojo causal_host_native_v1 /
                                                                                             causal/native_entry.mojo causal_native_v1

No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from causal.fn_entry import causal_fn_entry_v1, CAUSAL_FN_ABI, CAUSAL_FN_OPERATION_COUNT
from causal.host_entry import causal_host_native_v1
from causal.native_entry import causal_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F6C_ROUTE_TABLES = "mojolearn.causal.functions.v1"

#: The companion slot of the entry's requests (causal/fn_entry.mojo's module note).
comptime _CAUSAL_RUN_SLOT = 17


def fn_f6c_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CAUSAL_FN_ABI


def fn_f6c_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CAUSAL_FN_ABI:
        var route = FunctionRoute(EntryRef(causal_fn_entry_v1, entry_ref_word(m, v, CAUSAL_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_CAUSAL_RUN_SLOT, causal_host_native_v1)
        else:
            route.companion(_CAUSAL_RUN_SLOT, causal_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no F6c function row for table '" + table + "'")
