# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.sde (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.sde.functions.v1` (sde/sde_entry.mojo; core/schema/functions/sde.json). One entry on every column, which runs the paths on
the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit sde (tools/ops/capi_units.json;
capi/split/unit_sde.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sde.sde_entry import SDE_FN_ABI, SDE_FN_OPERATION_COUNT, sde_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SDE_ROUTE_TABLES = "mojolearn.sde.functions.v1"


def fn_sde_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == SDE_FN_ABI


def fn_sde_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.sde.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SDE_FN_ABI:
        return FunctionRoute(EntryRef(sde_fn_entry_v1, entry_ref_word(m, v, SDE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no stochastic solver row for table '" + table + "'")
