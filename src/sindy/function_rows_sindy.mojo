# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.sindy (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.sindy.functions.v1`
(sindy/sindy_entry.mojo; core/schema/functions/sindy.json). One entry on every column, which runs the launches on the column's own device.
Wired in core/function_route_rows.mojo and in the split library's unit sindy (tools/ops/capi_units.json; capi/split/unit_sindy.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sindy.reduced import SINDY_REDUCED_ABI, SINDY_REDUCED_OPERATION_COUNT, sindy_reduced_entry_v1
from sindy.sindy_entry import SINDY_FN_ABI, SINDY_FN_OPERATION_COUNT, sindy_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SINDY_ROUTE_TABLES = "mojolearn.sindy.functions.v1, mojolearn.sindy.reduced.v1"


def fn_sindy_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == SINDY_FN_ABI or table == SINDY_REDUCED_ABI


def fn_sindy_route(table: String) raises -> FunctionRoute:
    """The row of `table` (once per function per process, at its plan). The second one's function writes a program, on the host, on every
    column (sindy/reduced.mojo; core/schema/functions/dmd_program.json)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SINDY_FN_ABI:
        return FunctionRoute(EntryRef(sindy_fn_entry_v1, entry_ref_word(m, v, SINDY_FN_OPERATION_COUNT)))
    if table == SINDY_REDUCED_ABI:
        return FunctionRoute(EntryRef(sindy_reduced_entry_v1, entry_ref_word(m, v, SINDY_REDUCED_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no identification of dynamics row for table '" + table + "'")
