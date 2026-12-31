# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.dae (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.dae.functions.v1` (dae/dae_entry.mojo; core/schema/functions/dae.json). One entry on every column, which runs the states on
the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit dae (tools/ops/capi_units.json;
capi/split/unit_dae.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from dae.dae_entry import DAE_FN_ABI, DAE_FN_OPERATION_COUNT, dae_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DAE_ROUTE_TABLES = "mojolearn.dae.functions.v1"


def fn_dae_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DAE_FN_ABI


def fn_dae_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.dae.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DAE_FN_ABI:
        return FunctionRoute(EntryRef(dae_fn_entry_v1, entry_ref_word(m, v, DAE_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no differential-algebraic solver row for table '" + table + "'")
