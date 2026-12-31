# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of optimal transport (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.ot.functions.v1` (ot/ot_entry.mojo). The entry's steps run on the library's one column (ot/run.mojo), so the row has no
companion. Wired in core/function_route_rows.mojo and in the split library's unit ot (tools/ops/capi_units.json;
capi/split/unit_ot.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from ot.ot_entry import OT_ABI, OT_OPERATION_COUNT, ot_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_OT_ROUTE_TABLES = "mojolearn.ot.functions.v1"


def fn_ot_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == OT_ABI


def fn_ot_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == OT_ABI:
        return FunctionRoute(EntryRef(ot_fn_entry_v1, entry_ref_word(m, v, OT_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no ot row for table '" + table + "'")
