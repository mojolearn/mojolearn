# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.mechanics (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.mechanics.functions.v1`
(mechanics/mechanics_entry.mojo; core/schema/functions/mechanics.json). One entry on every column, which runs on the column's own device. Wired in
core/function_route_rows.mojo and in the split library's unit mechanics (tools/ops/capi_units.json; capi/split/unit_mechanics.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from mechanics.mechanics_entry import MECH_FN_ABI, MECH_FN_OPERATION_COUNT, mech_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MECHANICS_ROUTE_TABLES = "mojolearn.mechanics.functions.v1"


def fn_mechanics_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MECH_FN_ABI


def fn_mechanics_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.mechanics.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MECH_FN_ABI:
        return FunctionRoute(EntryRef(mech_fn_entry_v1, entry_ref_word(m, v, MECH_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no mechanics row for table '" + table + "'")
