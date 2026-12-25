# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane w530-t20 (2026-12-22; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.array.cumulative.v1` (autograd/array_cum_entry.mojo), which answers the public top-level functions cumsum
and cumprod (core/schema/functions/array_stats.json).

The entry runs on its column, named at compile time inside the entry (`array_cum_fn_v1[DEVICE]`), so the row has no
companion: the CPU column's instance on the host library, the device one on a GPU library (`comptime if
MEMBER_ROUTE_COLUMN_HOST`; a host build never elaborates the device instance). It imports only the scan bodies of
autograd/import_ops.mojo and sequence/ops.mojo's flushed primitives, never the Session's tables, so it is served by
the special unit beside the other plain-array numerics (special.logsumexp's table). Wired in
core/function_route_rows.mojo and in the split library's unit (tools/ops/capi_units.json; capi/split/unit_special.mojo).
No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from autograd.array_cum_entry import array_cum_fn_v1, CUM_FN_ABI, CUM_FN_OPERATION_COUNT

#: the tables this file routes, for the refusal's words (one line)
comptime FN_ARRAY_CUM_ROUTE_TABLES = "mojolearn.array.cumulative.v1"


def fn_array_cum_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CUM_FN_ABI


def fn_array_cum_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.array.cumulative.v1` on this library's column (once per function per process, at its
    plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CUM_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(array_cum_fn_v1[False], entry_ref_word(m, v, CUM_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(array_cum_fn_v1[True], entry_ref_word(m, v, CUM_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no array cumulative row for table '" + table + "'")
