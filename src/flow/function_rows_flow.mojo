# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.pde's flows (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.flow.functions.v2`
(flow/flow_entry.mojo; core/schema/functions/pde_flow.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit flow (tools/ops/capi_units.json; capi/split/unit_flow.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from flow.flow_entry import FLOW_FN_ABI, FLOW_FN_OPERATION_COUNT, flow_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FLOW_ROUTE_TABLES = "mojolearn.flow.functions.v2"


def fn_flow_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == FLOW_FN_ABI


def fn_flow_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.flow.functions.v2` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FLOW_FN_ABI:
        return FunctionRoute(EntryRef(flow_fn_entry_v1, entry_ref_word(m, v, FLOW_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no flow row for table '" + table + "'")
