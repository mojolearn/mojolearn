# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.dmd (lane w1293, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.dmd.functions.v1` (dmd/dmd_fn_entry.mojo; core/schema/functions/dmd.json). Its request begins as the linalg table's, with
the same three companions (decomposition/function_rows_linalg_matrix.mojo). Wired in core/function_route_rows.mojo and in the split
library's unit dmd (tools/ops/capi_units.json; capi/split/unit_dmd.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from dmd.dmd_fn_entry import DF_ABI, DF_OPERATION_COUNT, dmd_fn_v1
from gemm.linalg_fn_entry import LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_DMD_ROUTE_TABLES = "mojolearn.dmd.functions.v1"


def fn_dmd_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == DF_ABI


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    route.companion(LINALG_FN_LIN, seam_linalg_native())
    route.companion(LINALG_FN_XD, seam_xd_table())
    route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
    return route^


def fn_dmd_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == DF_ABI:
        var word = entry_ref_word(m, v, DF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(dmd_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(dmd_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no dmd row for table '" + table + "'")
