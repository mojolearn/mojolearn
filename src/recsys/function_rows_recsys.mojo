# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.recsys (core/function_route.mojo THE ROUTE ROWS): the entry table `mojolearn.recsys.functions.v1`
(recsys/recsys_entry.mojo; core/schema/functions/recsys.json), with x_decomp's table for the matrix products, which decides the column. Wired
in core/function_route_rows.mojo and in the split library's unit recsys (tools/ops/capi_units.json; capi/split/unit_recsys.mojo). No state (a
plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from recsys.recsys_entry import RS_FN_ABI, RS_FN_OPERATION_COUNT, recsys_fn_entry_v1
from recsys.words import A_TABLE
from x_decomp.seam_linalg import seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_RECSYS_ROUTE_TABLES = "mojolearn.recsys.functions.v1"


def fn_recsys_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == RS_FN_ABI


def fn_recsys_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == RS_FN_ABI:
        var route = FunctionRoute(EntryRef(recsys_fn_entry_v1, entry_ref_word(m, v, RS_FN_OPERATION_COUNT)))
        route.companion(A_TABLE, seam_xd_table())
        return route^
    raise Error("RuntimeError: mojolearn core: no recsys row for table '" + table + "'")
