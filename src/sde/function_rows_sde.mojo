# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of mojolearn.sde and mojolearn.kinetics (core/function_route.mojo THE ROUTE ROWS): the entry tables
`mojolearn.sde.functions.v1` (sde/sde_entry.mojo; core/schema/functions/sde.json) and `mojolearn.kinetics.functions.v1`
(sde/network_entry.mojo; core/schema/functions/kinetics.json). One entry each on every column, which runs the paths on
the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit sde (tools/ops/capi_units.json;
capi/split/unit_sde.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from sde.network_entry import NET_FN_ABI, NET_FN_OPERATION_COUNT, net_fn_entry_v1
from sde.sde_entry import SDE_FN_ABI, SDE_FN_OPERATION_COUNT, sde_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_SDE_ROUTE_TABLES = "mojolearn.sde.functions.v1, mojolearn.kinetics.functions.v1"


def fn_sde_route_serves(table: String) -> Bool:
    """Two compares; no state."""
    return table == SDE_FN_ABI or table == NET_FN_ABI


def fn_sde_route(table: String) raises -> FunctionRoute:
    """The row of a table of this file (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == SDE_FN_ABI:
        return FunctionRoute(EntryRef(sde_fn_entry_v1, entry_ref_word(m, v, SDE_FN_OPERATION_COUNT)))
    if table == NET_FN_ABI:
        return FunctionRoute(EntryRef(net_fn_entry_v1, entry_ref_word(m, v, NET_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no stochastic solver row for table '" + table + "'")
