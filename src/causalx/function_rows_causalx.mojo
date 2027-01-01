# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of mojolearn.causal's estimates of causalx/ (lane w1363, 2026-12-31; core/function_route.mojo THE ROUTE
ROWS): the entry table `mojolearn.causalx.functions.v1` (causalx/causalx_fn_entry.mojo; core/schema/functions/causalx.json). Its request
begins as the linalg table's, with the same three companions. Wired in core/function_route_rows.mojo and in the split library's unit
causalx (tools/ops/capi_units.json; capi/split/unit_causalx.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from causalx.causalx_fn_entry import CX_ABI, CX_OPERATION_COUNT, causalx_fn_v1
from gemm.linalg_fn_entry import LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_CAUSALX_ROUTE_TABLES = "mojolearn.causalx.functions.v1"


def fn_causalx_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == CX_ABI


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    route.companion(LINALG_FN_LIN, seam_linalg_native())
    route.companion(LINALG_FN_XD, seam_xd_table())
    route.companion(LINALG_FN_PKPD, seam_pkpd_entry())
    return route^


def fn_causalx_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == CX_ABI:
        var word = entry_ref_word(m, v, CX_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(causalx_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(causalx_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no causalx row for table '" + table + "'")
