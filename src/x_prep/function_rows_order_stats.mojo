# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w530-t20 (2026-12-22; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.array.order_stats.v1` (x_prep/order_stats_entry.mojo), which answers the public top-level functions
quantile, percentile, median, nanquantile, nanpercentile and nanmedian (core/schema/functions/array_stats.json).

ONE core entry for both columns, as the preprocessing functions' (metricsfn/function_rows_prep_fn.mojo): its program runs
on this library's x_prep route (x_prep/fn_prog_run.mojo `fn_select_plan`, compiled for this column: the host's units
on the CPU library, the device's on a GPU library). Wired in core/function_route_rows.mojo and in the split library's
metricsfn unit (tools/ops/capi_units.json; capi/split/unit_metricsfn.mojo). No state (a plan holds the row it
returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from x_prep.order_stats_entry import order_stats_fn_v1, ORDER_FN_ABI, ORDER_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ORDER_STATS_ROUTE_TABLES = "mojolearn.array.order_stats.v1"


def fn_order_stats_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == ORDER_FN_ABI


def fn_order_stats_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.array.order_stats.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == ORDER_FN_ABI:
        return FunctionRoute(EntryRef(order_stats_fn_v1, entry_ref_word(m, v, ORDER_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no array order-statistics row for table '" + table + "'")
