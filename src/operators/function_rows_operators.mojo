# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of lane w1188 (2026-12-30; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.sparse.operator.v1` (operators/operator_fn_entry.mojo), which answers sparse.linalg's linear operators
(core/schema/functions/sparse_linalg_operator.json). The entry runs its own kernels on the column it is named for at compile
time, so the row has no companion. Wired in core/function_route_rows.mojo and in the split library's operators unit
(tools/ops/capi_units.json; capi/split/unit_operators.mojo). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from operators.operator_fn_entry import OP_FN_ABI, OP_FN_OPERATION_COUNT, operator_fn_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_OPERATORS_ROUTE_TABLES = "mojolearn.sparse.operator.v1"


def fn_operators_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == OP_FN_ABI


def fn_operators_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == OP_FN_ABI:
        var word = entry_ref_word(m, v, OP_FN_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(operator_fn_v1[False], word))
        else:
            return FunctionRoute(EntryRef(operator_fn_v1[True], word))
    raise Error("RuntimeError: mojolearn core: no linear operator row for table '" + table + "'")
