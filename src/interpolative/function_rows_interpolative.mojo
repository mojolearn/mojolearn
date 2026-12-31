# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of linalg.interpolative (lane w1236, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry
table `mojolearn.linalg.interpolative.v1` (interpolative/interpolative_fn_entry.mojo;
core/schema/functions/linalg_interpolative.json). Its request is the linalg table's, with the same three companions
(decomposition/function_rows_linalg_matrix.mojo). Wired in core/function_route_rows.mojo and in the split library's unit
interpolative (tools/ops/capi_units.json; capi/split/unit_interpolative.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from gemm.linalg_fn_entry import LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD
from interpolative.interpolative_fn_entry import IF_ABI, IF_OPERATION_COUNT, interpolative_fn_v1
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_INTERPOLATIVE_ROUTE_TABLES = "mojolearn.linalg.interpolative.v1"


def fn_interpolative_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == IF_ABI


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    route.companion(LINALG_FN_LIN, seam_linalg_native())
    route.companion(LINALG_FN_XD, seam_xd_table())
    route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
    return route^


def fn_interpolative_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == IF_ABI:
        var word = entry_ref_word(m, v, IF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(interpolative_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(interpolative_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no linalg.interpolative row for table '" + table + "'")
