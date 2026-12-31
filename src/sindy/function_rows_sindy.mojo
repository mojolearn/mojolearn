# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.sindy (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.sindy.functions.v1`
(sindy/sindy_entry.mojo; core/schema/functions/sindy.json). One entry on every column, which runs the launches on the column's own device.
Wired in core/function_route_rows.mojo and in the split library's unit sindy (tools/ops/capi_units.json; capi/split/unit_sindy.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sindy.sindy_entry import SINDY_FN_ABI, SINDY_FN_OPERATION_COUNT, sindy_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SINDY_ROUTE_TABLES = "mojolearn.sindy.functions.v1"


def fn_sindy_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SINDY_FN_ABI


def fn_sindy_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.sindy.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SINDY_FN_ABI:
        return FunctionRoute(EntryRef(sindy_fn_entry_v1, entry_ref_word(m, v, SINDY_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no identification of dynamics row for table '" + table + "'")
