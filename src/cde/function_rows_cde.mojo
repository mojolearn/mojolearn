# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.cde (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.cde.functions.v1`
(cde/cde_entry.mojo; core/schema/functions/cde.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit cde (tools/ops/capi_units.json; capi/split/unit_cde.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from cde.cde_entry import CDE_FN_ABI, CDE_FN_OPERATION_COUNT, cde_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CDE_ROUTE_TABLES = "mojolearn.cde.functions.v1"


def fn_cde_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CDE_FN_ABI


def fn_cde_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.cde.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CDE_FN_ABI:
        return FunctionRoute(EntryRef(cde_fn_entry_v1, entry_ref_word(m, v, CDE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no controlled equation row for table '" + table + "'")
