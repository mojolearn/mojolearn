# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route row of algebraic multigrid (lane w1204, 2026-12-31; core/function_route.mojo THE ROUTE ROWS): the entry
table `mojolearn.sparse.multigrid.v1` (multigrid/multigrid_fn_entry.mojo; core/schema/functions/sparse_linalg_multigrid.json). Its
companions are the column's linalg, x_decomp and pkpd tables, which linalg.pinvh's entry is lent for the coarsest level, as
the row of sparse.linalg.funm_multiply_krylov has them. Wired in core/function_route_rows.mojo and in the split library's unit
multigrid (tools/ops/capi_units.json; capi/split/unit_multigrid.mojo). No state (a plan holds the row it returns)."""
from core.entry_table import EntryRef, entry_ref_word
from core.function_route_type import FunctionRoute
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from multigrid.multigrid_fn_entry import MF_ABI, MF_LIN, MF_OPERATION_COUNT, MF_PKPD, MF_XD, multigrid_fn_v1
from pkpd.seam_pkpd import seam_pkpd_entry
from x_decomp.seam_linalg import seam_linalg_native, seam_xd_table

#: the tables this file routes, for the refusal's words (one line)
comptime FN_MULTIGRID_ROUTE_TABLES = "mojolearn.sparse.multigrid.v1"


def fn_multigrid_route_serves(table: String) -> Bool:
    """One compare; no state."""
    return table == MF_ABI


def _with_tables(var route: FunctionRoute) raises -> FunctionRoute:
    route.companion(MF_LIN, seam_linalg_native())
    route.companion(MF_XD, seam_xd_table())
    route.companion(MF_PKPD, seam_pkpd_entry())
    return route^


def fn_multigrid_route(table: String) raises -> FunctionRoute:
    """The row of `table` on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == MF_ABI:
        var word = entry_ref_word(m, v, MF_OPERATION_COUNT)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _with_tables(FunctionRoute(EntryRef(multigrid_fn_v1[False], word)))
        else:
            return _with_tables(FunctionRoute(EntryRef(multigrid_fn_v1[True], word)))
    raise Error("RuntimeError: mojolearn core: no multigrid row for table '" + table + "'")
