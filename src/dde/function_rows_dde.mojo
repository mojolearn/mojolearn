# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.dde (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.dde.functions.v1` (dde/dde_entry.mojo; core/schema/functions/dde.json). One entry on every column, which runs the
trajectories on the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit dde
(tools/ops/capi_units.json; capi/split/unit_dde.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from dde.dde_entry import DDE_FN_ABI, DDE_FN_OPERATION_COUNT, dde_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DDE_ROUTE_TABLES = "mojolearn.dde.functions.v1"


def fn_dde_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DDE_FN_ABI


def fn_dde_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.dde.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DDE_FN_ABI:
        return FunctionRoute(EntryRef(dde_fn_entry_v1, entry_ref_word(m, v, DDE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no delay equation row for table '" + table + "'")
