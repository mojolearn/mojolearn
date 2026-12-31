# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the pictures' coordinates (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.plots.functions.v1` (plots/plots_entry.mojo). ONE host entry on every column. Wired in core/function_route_rows.mojo and in
the split library's unit plots (tools/ops/capi_units.json; capi/split/unit_plots.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from plots.plots_entry import PL_ABI, PL_OPERATION_COUNT, plots_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_PLOTS_ROUTE_TABLES = "mojolearn.plots.functions.v1"


def fn_plots_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == PL_ABI


def fn_plots_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.plots.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == PL_ABI:
        return FunctionRoute(EntryRef(plots_fn_entry_v1, entry_ref_word(m, v, PL_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no plots row for table '" + table + "'")
