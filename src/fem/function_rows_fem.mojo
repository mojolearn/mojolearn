# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.fem (lane w1234, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.fem.functions.v2` (fem/table_entry.mojo; core/schema/functions/fem.json and fem_forms.json). One entry on every column, which runs
the steps on the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit fem
(tools/ops/capi_units.json; capi/split/unit_fem.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from fem.table_entry import FEM_FN_ABI, FEM_FN_OPERATION_COUNT, fem_fn_entry_v2

#: the tables this file routes, for the refusal's words (one line)
comptime FN_FEM_ROUTE_TABLES = "mojolearn.fem.functions.v2"


def fn_fem_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == FEM_FN_ABI


def fn_fem_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.fem.functions.v2` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == FEM_FN_ABI:
        return FunctionRoute(EntryRef(fem_fn_entry_v2, entry_ref_word(m, v, FEM_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no finite element row for table '" + table + "'")
