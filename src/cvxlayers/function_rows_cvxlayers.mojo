# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.cvxlayers (core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.cvxlayers.functions.v1` (cvxlayers/cvxlayers_fn_entry.mojo; core/schema/functions/cvxlayers.json). One entry on every column, which
solves on the column's own device. Wired in core/function_route_rows.mojo and in the split library's unit cvxlayers (tools/ops/capi_units.json;
capi/split/unit_cvxlayers.mojo). No state."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from cvxlayers.cvxlayers_fn_entry import CVX_FN_ABI, CVX_FN_OPERATION_COUNT, cvxlayers_fn_entry_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CVXLAYERS_ROUTE_TABLES = "mojolearn.cvxlayers.functions.v1"


def fn_cvxlayers_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CVX_FN_ABI


def fn_cvxlayers_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.cvxlayers.functions.v1` (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CVX_FN_ABI:
        return FunctionRoute(EntryRef(cvxlayers_fn_entry_v1, entry_ref_word(m, v, CVX_FN_OPERATION_COUNT)))
    raise Error("RuntimeError: mojolearn core: no convex layers row for table '" + table + "'")
