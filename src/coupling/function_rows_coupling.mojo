# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of the coupling functions (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.coupling.functions.v2`
(coupling/coupling_entry.mojo; core/schema/functions/coupling.json). One entry on every column. Wired in core/function_route_rows.mojo and in the split
library's unit coupling (tools/ops/capi_units.json; capi/split/unit_coupling.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from coupling.coupling_entry import COUPLING_FN_ABI, COUPLING_FN_OPERATION_COUNT, coupling_fn_entry_v2

#: the tables this file routes, for the refusal's words (one line)
comptime FN_COUPLING_ROUTE_TABLES = "mojolearn.coupling.functions.v2"


def fn_coupling_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == COUPLING_FN_ABI


def fn_coupling_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.coupling.functions.v2` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == COUPLING_FN_ABI:
        return FunctionRoute(EntryRef(coupling_fn_entry_v2, entry_ref_word(m, v, COUPLING_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no coupling row for table '" + table + "'")
