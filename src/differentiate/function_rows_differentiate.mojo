# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.differentiate (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.differentiate.functions.v1` (differentiate/differentiate_entry.mojo; core/schema/functions/differentiate.json). One entry on every
column, which runs the units on the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit
differentiate (tools/ops/capi_units.json; capi/split/unit_differentiate.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from differentiate.differentiate_entry import DQ_FN_ABI, DQ_FN_OPERATION_COUNT, differentiate_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DIFFERENTIATE_ROUTE_TABLES = "mojolearn.differentiate.functions.v1"


def fn_differentiate_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DQ_FN_ABI


def fn_differentiate_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.differentiate.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DQ_FN_ABI:
        return FunctionRoute(EntryRef(differentiate_fn_entry_v1, entry_ref_word(m, v, DQ_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no numerical derivative row for table '" + table + "'")
